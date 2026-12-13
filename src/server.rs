//! Loopback-only subset of the OpenAI completions API.
use crate::inference::{LoadedModel, Options};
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
    sync::{atomic::AtomicBool, Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Clone)]
struct ServerState {
    model: Arc<Mutex<LoadedModel>>,
    name: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Stop {
    One(String),
    Many(Vec<String>),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatRequest {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u32>,
    stop: Option<Stop>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletionRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u32>,
    stop: Option<Stop>,
}
struct Settings {
    options: Options,
    temperature: f32,
    top_p: f32,
    stop: Vec<Vec<u8>>,
}
enum Input {
    Chat(Vec<(String, String)>),
    Plain(String),
}
impl Input {
    fn prompt(self, model: &mut LoadedModel) -> Result<String, String> {
        match self {
            Self::Plain(text) => Ok(text),
            Self::Chat(messages) => {
                let refs: Vec<_> = messages
                    .iter()
                    .map(|(role, text)| (role.as_str(), text.as_str()))
                    .collect();
                if let Some(formatted) = model.format_chat(&refs)? {
                    return Ok(formatted);
                }
                let mut text = String::new();
                for (role, content) in messages {
                    text.push_str(&format!("{role}: {content}\n"));
                }
                text.push_str("assistant: ");
                Ok(text)
            }
        }
    }
}
fn settings(
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u32>,
    stop: Option<Stop>,
) -> Result<Settings, Response> {
    let options = Options {
        max_tokens: max_tokens.unwrap_or(32),
        seed: seed.unwrap_or(42),
        ..Default::default()
    };
    let temperature = temperature.unwrap_or(1.0);
    let top_p = top_p.unwrap_or(1.0);
    if !(1..=4096).contains(&options.max_tokens)
        || !temperature.is_finite()
        || !(0.0..=10.0).contains(&temperature)
        || !top_p.is_finite()
        || !(0.0..=1.0).contains(&top_p)
        || top_p == 0.0
    {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "invalid max_tokens, temperature or top_p",
        ));
    }
    let stops = match stop {
        None => vec![],
        Some(Stop::One(one)) => vec![one],
        Some(Stop::Many(many)) => many,
    };
    if stops.len() > 8 || stops.iter().any(|s| s.is_empty() || s.len() > 256) {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "stop must contain 1 to 8 nonempty strings of at most 256 bytes",
        ));
    }
    Ok(Settings {
        options,
        temperature,
        top_p,
        stop: stops.into_iter().map(String::into_bytes).collect(),
    })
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
/// Holds just enough trailing bytes to prevent a stop sequence spanning token boundaries from leaking.
struct StopFilter {
    pending: Vec<u8>,
    stops: Vec<Vec<u8>>,
    stopped: bool,
}
impl StopFilter {
    fn new(stops: Vec<Vec<u8>>) -> Self {
        Self {
            pending: Vec::new(),
            stops,
            stopped: false,
        }
    }
    fn feed(&mut self, piece: &[u8]) -> (Vec<u8>, bool) {
        self.pending.extend_from_slice(piece);
        let first = self
            .stops
            .iter()
            .filter_map(|s| self.pending.windows(s.len()).position(|w| w == s))
            .min();
        if let Some(at) = first {
            self.stopped = true;
            let prefix = self.pending[..at].to_vec();
            self.pending.clear();
            return (prefix, false);
        }
        let keep = self.stops.iter().map(|s| s.len() - 1).max().unwrap_or(0);
        let count = self.pending.len().saturating_sub(keep);
        let prefix = self.pending.drain(..count).collect();
        (prefix, true)
    }
    fn finish(self) -> Vec<u8> {
        if self.stopped {
            vec![]
        } else {
            self.pending
        }
    }
}
fn infer(
    model: &mut LoadedModel,
    input: Input,
    settings: Settings,
    mut emit: impl FnMut(&[u8]) -> bool,
) -> Result<String, String> {
    let prompt = input.prompt(model)?;
    let mut filter = StopFilter::new(settings.stop);
    let mut visible = Vec::new();
    model.generate_stream(
        &prompt,
        settings.options,
        settings.temperature,
        settings.top_p,
        &AtomicBool::new(false),
        |piece| {
            let (bytes, keep_going) = filter.feed(piece);
            visible.extend_from_slice(&bytes);
            (bytes.is_empty() || emit(&bytes)) && keep_going
        },
    )?;
    let last = filter.finish();
    if !last.is_empty() {
        visible.extend_from_slice(&last);
        let _ = emit(&last);
    }
    String::from_utf8(visible).map_err(|e| e.to_string())
}
async fn chat(State(state): State<ServerState>, Json(req): Json<ChatRequest>) -> Response {
    if req.model != state.name {
        return error(StatusCode::NOT_FOUND, "unknown model");
    }
    if req.messages.is_empty()
        || req
            .messages
            .iter()
            .any(|m| !["system", "user", "assistant"].contains(&m.role.as_str()))
    {
        return error(
            StatusCode::BAD_REQUEST,
            "messages must have supported roles",
        );
    }
    let settings = match settings(
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.seed,
        req.stop,
    ) {
        Ok(s) => s,
        Err(e) => return e,
    };
    let input = Input::Chat(
        req.messages
            .into_iter()
            .map(|m| (m.role, m.content))
            .collect(),
    );
    respond(state, input, settings, req.stream, true).await
}
async fn completions(
    State(state): State<ServerState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    if req.model != state.name {
        return error(StatusCode::NOT_FOUND, "unknown model");
    }
    let settings = match settings(
        req.max_tokens,
        req.temperature,
        req.top_p,
        req.seed,
        req.stop,
    ) {
        Ok(s) => s,
        Err(e) => return e,
    };
    respond(state, Input::Plain(req.prompt), settings, req.stream, false).await
}
async fn respond(
    state: ServerState,
    input: Input,
    settings: Settings,
    stream: bool,
    chat: bool,
) -> Response {
    let id = format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, timestamp());
    let created = timestamp();
    if stream {
        stream_response(state, input, settings, chat, id, created)
    } else {
        let name = state.name.clone();
        let result = tokio::task::spawn_blocking(move || {
            let mut model = state
                .model
                .lock()
                .map_err(|_| "model lock poisoned".to_owned())?;
            infer(&mut model, input, settings, |_| true)
        })
        .await;
        match result {
            Ok(Ok(text)) => {
                let choice = if chat {
                    json!({"index":0,"message":{"role":"assistant","content":text},"finish_reason":"stop"})
                } else {
                    json!({"index":0,"text":text,"finish_reason":"stop"})
                };
                Json(
                    json!({"id":id,"object":if chat {"chat.completion"} else {"text_completion"},
                    "created":created,"model":name,"choices":[choice]}),
                )
                .into_response()
            }
            Ok(Err(message)) => error(StatusCode::UNPROCESSABLE_ENTITY, &message),
            Err(_) => error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "generation worker failed",
            ),
        }
    }
}
fn stream_response(
    state: ServerState,
    input: Input,
    settings: Settings,
    chat: bool,
    id: String,
    created: u64,
) -> Response {
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(32);
    tokio::task::spawn_blocking(move || {
        let name = state.name.clone();
        let packet = |text: &str, finish: Value| {
            let choice = if chat {
                json!({"index":0,"delta":{"content":text},"finish_reason":finish})
            } else {
                json!({"index":0,"text":text,"finish_reason":finish})
            };
            json!({"id":id,"object":if chat {"chat.completion.chunk"} else {"text_completion"},
                "created":created,"model":name,"choices":[choice]})
        };
        let send = |value: Value| {
            sender
                .blocking_send(Ok(Event::default().data(value.to_string())))
                .is_ok()
        };
        let mut utf8 = Vec::new();
        let result = state
            .model
            .lock()
            .map_err(|_| "model lock poisoned".to_owned())
            .and_then(|mut model| {
                infer(&mut model, input, settings, |bytes| {
                    utf8.extend_from_slice(bytes);
                    if let Ok(text) = std::str::from_utf8(&utf8) {
                        let ok = send(packet(text, Value::Null));
                        utf8.clear();
                        ok
                    } else {
                        true
                    }
                })
            });
        match result {
            Ok(_) => {
                if send(packet("", json!("stop"))) {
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
/// Bind to loopback only; model freed when the server state and workers are dropped.
pub async fn serve(path: PathBuf, port: u16) -> Result<(), String> {
    let name = path
        .file_name()
        .ok_or("invalid model path")?
        .to_string_lossy()
        .into_owned();
    let model = tokio::task::spawn_blocking(move || LoadedModel::open(&path))
        .await
        .map_err(|e| e.to_string())??;
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .layer(DefaultBodyLimit::max(1024 * 1024))
        .with_state(ServerState {
            model: Arc::new(Mutex::new(model)),
            name,
        });
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .map_err(|e| e.to_string())?;
    eprintln!("GGUF-Chunker API listening on http://127.0.0.1:{port}");
    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stop_across_piece_boundary() {
        let mut filter = StopFilter::new(vec![b"STOP".to_vec()]);
        let (first, keep) = filter.feed(b"hello ST");
        assert!(keep);
        assert_eq!(first, b"hello");
        let (second, keep) = filter.feed(b"OP hidden");
        assert!(!keep);
        assert_eq!(second, b" ");
        assert!(filter.finish().is_empty());
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        if let Ok(mut terminate) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {},
                _ = terminate.recv() => {},
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
