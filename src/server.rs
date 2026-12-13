//! Loopback-only subset of the OpenAI chat completions API.
use crate::inference::{self, Options};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    response::{
        sse::{Event, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    convert::Infallible,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
struct ServerState {
    model: PathBuf,
    name: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    seed: Option<u32>,
}
fn timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}
fn error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(json!({"error":{"message":message,"type":"invalid_request_error"}})),
    )
        .into_response()
}
async fn models(State(state): State<ServerState>) -> Json<Value> {
    Json(json!({"object":"list","data":[{"id":state.name,"object":"model","owned_by":"local"}]}))
}
fn prepare(req: &ChatRequest, state: &ServerState) -> Result<(String, Options), Response> {
    if req.model != state.name {
        return Err(error(StatusCode::NOT_FOUND, "unknown model"));
    }
    if req.messages.is_empty() {
        return Err(error(StatusCode::BAD_REQUEST, "messages must not be empty"));
    }
    let mut prompt = String::new();
    for message in &req.messages {
        if !["system", "user", "assistant"].contains(&message.role.as_str()) {
            return Err(error(StatusCode::BAD_REQUEST, "unsupported message role"));
        }
        prompt.push_str(&message.role);
        prompt.push_str(": ");
        prompt.push_str(&message.content);
        prompt.push('\n');
    }
    prompt.push_str("assistant: ");
    let options = Options {
        max_tokens: req.max_tokens.unwrap_or(32),
        seed: req.seed.unwrap_or(42),
        ..Default::default()
    };
    if !(1..=4096).contains(&options.max_tokens) {
        return Err(error(StatusCode::BAD_REQUEST, "max_tokens must be 1..4096"));
    }
    Ok((prompt, options))
}
async fn chat(State(state): State<ServerState>, Json(req): Json<ChatRequest>) -> Response {
    let (prompt, options) = match prepare(&req, &state) {
        Ok(value) => value,
        Err(response) => return response,
    };
    let id = format!("chatcmpl-{}", timestamp());
    let created = timestamp();
    if req.stream {
        stream_chat(state, prompt, options, id, created)
    } else {
        let result = tokio::task::spawn_blocking(move || {
            inference::generate_stream(
                &state.model,
                &prompt,
                options,
                &AtomicBool::new(false),
                |_| true,
            )
        })
        .await;
        match result {
            Ok(Ok(text)) => Json(json!({"id":id,"object":"chat.completion","created":created,
                "model":req.model,"choices":[{"index":0,"message":{"role":"assistant","content":text},"finish_reason":"stop"}]})).into_response(),
            Ok(Err(message)) => error(StatusCode::UNPROCESSABLE_ENTITY, &message),
            Err(_) => error(StatusCode::INTERNAL_SERVER_ERROR, "generation worker failed"),
        }
    }
}
fn stream_chat(
    state: ServerState,
    prompt: String,
    options: Options,
    id: String,
    created: u64,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::task::spawn_blocking(move || {
        let name = state.name.clone();
        let packet = |delta: Value, finish: Value| {
            json!({"id":id,"object":"chat.completion.chunk",
            "created":created,"model":name,"choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
        };
        let send = |value: Value| {
            sender
                .blocking_send(Ok(Event::default().data(value.to_string())))
                .is_ok()
        };
        if !send(packet(json!({"role":"assistant"}), Value::Null)) {
            return;
        }
        let mut pending = Vec::new();
        let result = inference::generate_stream(
            &state.model,
            &prompt,
            options,
            &AtomicBool::new(false),
            |piece| {
                pending.extend_from_slice(piece);
                match std::str::from_utf8(&pending) {
                    Ok(text) => {
                        let sent = send(packet(json!({"content":text}), Value::Null));
                        pending.clear();
                        sent
                    }
                    Err(error) if error.error_len().is_none() => true, // incomplete code point
                    Err(_) => {
                        let text = String::from_utf8_lossy(&pending).into_owned();
                        pending.clear();
                        send(packet(json!({"content":text}), Value::Null))
                    }
                }
            },
        );
        if !pending.is_empty()
            && !send(packet(
                json!({"content":String::from_utf8_lossy(&pending)}),
                Value::Null,
            ))
        {
            return;
        }
        match result {
            Ok(_) => {
                if send(packet(json!({}), json!("stop"))) {
                    let _ = sender.blocking_send(Ok(Event::default().data("[DONE]")));
                }
            }
            Err(message) => {
                let _ = sender.blocking_send(Ok(Event::default()
                    .event("error")
                    .data(json!({"error":{"message":message}}).to_string())));
            }
        }
    });
    Sse::new(ReceiverStream::new(receiver)).into_response()
}
/// Bind to loopback only; no remote access, authentication, or telemetry.
pub async fn serve(model: PathBuf, port: u16) -> Result<(), String> {
    if !model.is_file() {
        return Err("model file does not exist".into());
    }
    let name = model
        .file_name()
        .ok_or("invalid model path")?
        .to_string_lossy()
        .into_owned();
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(1024 * 1024))
        .with_state(ServerState { model, name });
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|e| e.to_string())?;
    eprintln!("GGUF-Chunker API listening on http://127.0.0.1:{port}");
    axum::serve(listener, router)
        .await
        .map_err(|e| e.to_string())
}
