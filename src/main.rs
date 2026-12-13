use gguf_chunker::{inference, split, Gguf};
use std::{env, path::Path, process};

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
fn run(args: &[String]) -> Result<(), String> {
    match args {
        [_, command, model, flag, prompt] if command == "chat" && flag == "--prompt" => {
            let text = inference::generate(Path::new(model), prompt, 32, 42)?;
            println!("{text}");
            Ok(())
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
        _ => Err("usage: gguf-chunker chat <model.gguf> --prompt <text> | inspect <model.gguf> | split <model.gguf> --out <dir> [--max-chunk 512MB] | merge <dir> --out <rebuilt.gguf>".to_owned()),
    }
}
fn main() {
    let args: Vec<String> = env::args().collect();
    if let Err(error) = run(&args) {
        eprintln!("{error}");
        process::exit(1);
    }
}
