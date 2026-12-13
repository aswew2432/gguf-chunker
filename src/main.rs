use gguf_chunker::{inference, loader, profile, ranking, server, split, Gguf};
use std::{
    env,
    io::{self, Write},
    path::Path,
    process,
    sync::{atomic::AtomicBool, Arc},
};

fn size(text: &str) -> Result<u64, String> {
    let upper = text.to_ascii_uppercase();
    let (digits, multiplier) = if let Some(digits) = upper.strip_suffix("GB") {
        (digits, 1_000_000_000)
    } else if let Some(digits) = upper.strip_suffix("MB") {
        (digits, 1_000_000)
    } else if let Some(digits) = upper.strip_suffix("KB") {
        (digits, 1_000)
    } else {
        (upper.as_str(), 1)
    };
    digits
        .parse::<u64>()
        .map_err(|e| e.to_string())?
        .checked_mul(multiplier)
        .filter(|n| *n > 0)
        .ok_or_else(|| "invalid chunk size".to_owned())
}
fn chat(model: &Path, args: &[String]) -> Result<(), String> {
    let mut prompt = None;
    let mut stop = None;
    let mut options = inference::Options::default();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        if key == "--mlock" {
            options.mlock = true;
            i += 1;
            continue;
        }
        let value = args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key {
            "--prompt" => prompt = Some(value.as_str()),
            "--stop" => stop = Some(value.as_bytes()),
            "--max-tokens" => {
                options.max_tokens = value.parse().map_err(|_| "invalid max-tokens")?
            }
            "--seed" => options.seed = value.parse().map_err(|_| "invalid seed")?,
            "--threads" => options.threads = value.parse().map_err(|_| "invalid threads")?,
            "--context-size" => {
                options.context_size = value.parse().map_err(|_| "invalid context-size")?
            }
            _ => return Err(format!("unknown chat option {key}")),
        }
        i += 2;
    }
    let prompt = prompt.ok_or("chat requires --prompt")?;
    if stop.is_some_and(|bytes: &[u8]| bytes.is_empty()) {
        return Err("stop sequence must not be empty".into());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let signal = Arc::clone(&cancel);
    ctrlc::set_handler(move || signal.store(true, std::sync::atomic::Ordering::Relaxed))
        .map_err(|e| format!("could not register Ctrl+C handler: {e}"))?;
    let mut pending = Vec::new();
    let mut output_error = None;
    let _ = inference::generate_stream(model, prompt, options, &cancel, |piece| {
        pending.extend_from_slice(piece);
        let (write_len, found) = if let Some(needle) = stop {
            if let Some(index) = pending
                .windows(needle.len())
                .position(|part| part == needle)
            {
                (index, true)
            } else {
                (pending.len().saturating_sub(needle.len() - 1), false)
            }
        } else {
            (pending.len(), false)
        };
        if let Err(error) = io::stdout()
            .write_all(&pending[..write_len])
            .and_then(|_| io::stdout().flush())
        {
            output_error = Some(error.to_string());
            return false;
        }
        pending.drain(..write_len);
        !found
    })?;
    if let Some(error) = output_error {
        return Err(error);
    }
    // A stop match remains buffered and must not be printed.
    if !stop.is_some_and(|needle| pending.windows(needle.len()).any(|part| part == needle)) {
        io::stdout()
            .write_all(&pending)
            .map_err(|e| e.to_string())?;
    }
    println!();
    Ok(())
}

fn rank(dir: &Path, args: &[String]) -> Result<(), String> {
    let mut manifest = ranking::load(dir).map_err(|e| e.to_string())?;
    match args {
        [] => {}
        [flag, id] if flag == "--pin" || flag == "--unpin" => {
            let id: usize = id.parse().map_err(|_| "invalid chunk id")?;
            ranking::pin(&mut manifest, id, flag == "--pin").map_err(|e| e.to_string())?;
            ranking::save(dir, &manifest).map_err(|e| e.to_string())?;
        }
        [flag, id, target, before] if flag == "--move" && target == "--before" => {
            let id: usize = id.parse().map_err(|_| "invalid chunk id")?;
            let before: usize = before.parse().map_err(|_| "invalid target id")?;
            ranking::move_before(&mut manifest, id, before).map_err(|e| e.to_string())?;
            ranking::save(dir, &manifest).map_err(|e| e.to_string())?;
        }
        _ => {
            return Err(
                "usage: rank <chunks-dir> [--pin ID | --unpin ID | --move ID --before ID]".into(),
            )
        }
    }
    for chunk in ranking::ordered(&manifest) {
        println!(
            "{} priority={} role={} layer={:?} pinned={} size={}",
            chunk.id,
            chunk.priority_score,
            chunk.role,
            chunk.layer_index,
            chunk.pinned,
            chunk.byte_size
        );
    }
    Ok(())
}

fn cache(dir: &Path, args: &[String]) -> Result<(), String> {
    let (budget, id) = match args {
        [flag, amount] if flag == "--ram-budget" => (size(amount)?, None),
        [flag, amount, get, id] if flag == "--ram-budget" && get == "--get" => (
            size(amount)?,
            Some(id.parse::<usize>().map_err(|_| "invalid chunk id")?),
        ),
        _ => return Err("usage: cache <chunks-dir> --ram-budget 8GB [--get ID]".into()),
    };
    let cache = loader::ChunkCache::open(dir, budget).map_err(|e| e.to_string())?;
    if let Some(id) = id {
        let lease = cache.get(id).map_err(|e| e.to_string())?;
        println!("chunk {id}: {} bytes", lease.bytes().len());
    }
    let stats = cache.stats();
    println!(
        "loaded={:?} mapped_bytes={} hits={} misses={} evictions={} load_times={:?}",
        stats.loaded_chunks,
        stats.mapped_bytes,
        stats.hits,
        stats.misses,
        stats.evictions,
        stats.load_times
    );
    Ok(())
}

fn profile(dir: &Path, args: &[String]) -> Result<(), String> {
    let (model, prompts, max_tokens) = match args {
        [model_flag, model, prompts_flag, prompts] if model_flag == "--model" && prompts_flag == "--prompts" =>
            (model, prompts, 32),
        [model_flag, model, prompts_flag, prompts, max_flag, max] if model_flag == "--model" && prompts_flag == "--prompts" && max_flag == "--max-tokens" =>
            (model, prompts, max.parse().map_err(|_| "invalid max-tokens")?),
        _ => return Err("usage: profile <chunks-dir> --model <model.gguf> --prompts <prompts.txt> [--max-tokens N]".into()),
    };
    let manifest = profile::run(dir, Path::new(model), Path::new(prompts), max_tokens)?;
    for chunk in ranking::ordered(&manifest) {
        println!(
            "{} role={} layer={:?} generated_passes={} priority={}",
            chunk.id, chunk.role, chunk.layer_index, chunk.profile_hits, chunk.priority_score
        );
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    match args {
        [_, command, dir, rest @ ..] if command == "profile" => profile(Path::new(dir), rest),
        [_, command, dir, rest @ ..] if command == "cache" => cache(Path::new(dir), rest),
        [_, command, dir, rest @ ..] if command == "rank" => rank(Path::new(dir), rest),
        [_, command, model, rest @ ..] if command == "chat" => chat(Path::new(model), rest),
        [_, command, model, flag, port] if command == "serve" && flag == "--port" => {
            let port: u16 = port.parse().map_err(|_| "invalid port")?;
            let runtime = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
            runtime.block_on(server::serve(Path::new(model).to_path_buf(), port))
        }
        [_, command, model] if command == "serve" => {
            let runtime = tokio::runtime::Runtime::new().map_err(|e| e.to_string())?;
            runtime.block_on(server::serve(Path::new(model).to_path_buf(), 8080))
        }
        [_, command, path] if command == "inspect" => {
            let model = Gguf::open(path).map_err(|e| e.to_string())?;
            println!("GGUF v{} | {} tensors | {} metadata entries | alignment {} | data at {} | file size {}", model.version, model.tensors.len(), model.metadata.len(), model.alignment, model.data_offset, model.file_size);
            for entry in model.metadata { println!("{}: {:?}", entry.key, entry.value); }
            for tensor in model.tensors { println!("{}: {:?} type={} offset={}", tensor.name, tensor.dimensions, tensor.ggml_type, tensor.offset); }
            Ok(())
        }
        [_, command, path, flag, output] if command == "split" && flag == "--out" => {
            split::split(Path::new(path), Path::new(output), 512_000_000).map_err(|e| e.to_string())?;
            Ok(())
        }
        [_, command, path, flag, output, option, max] if command == "split" && flag == "--out" && option == "--max-chunk" => {
            split::split(Path::new(path), Path::new(output), size(max)?).map_err(|e| e.to_string())?;
            Ok(())
        }
        [_, command, dir, flag, output] if command == "merge" && flag == "--out" => {
            split::merge(Path::new(dir), Path::new(output)).map_err(|e| e.to_string())
        }
        _ => Err("usage: gguf-chunker profile <chunks-dir> --model <model.gguf> --prompts <prompts.txt> [--max-tokens N] | cache <chunks-dir> --ram-budget 8GB [--get ID] | rank <chunks-dir> [--pin ID | --unpin ID | --move ID --before ID] | serve <model.gguf> [--port 8080] | chat <model.gguf> --prompt <text> [--max-tokens N] [--seed N] [--threads N] [--context-size N] [--mlock] [--stop TEXT] | inspect <model.gguf> | split <model.gguf> --out <dir> [--max-chunk 512MB] | merge <dir> --out <rebuilt.gguf>".to_owned()),
    }
}
fn main() {
    let args: Vec<String> = env::args().collect();
    if let Err(error) = run(&args) {
        eprintln!("{error}");
        process::exit(1);
    }
}
