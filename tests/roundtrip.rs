use gguf_chunker::split::{merge, split};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
fn text(out: &mut Vec<u8>, value: &str) {
    out.extend((value.len() as u64).to_le_bytes());
    out.extend(value.as_bytes());
}
fn fixture() -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(3u64.to_le_bytes());
    out.extend(1u64.to_le_bytes());
    text(&mut out, "general.alignment");
    out.extend(4u32.to_le_bytes());
    out.extend(32u32.to_le_bytes());
    for (name, offset) in [
        ("token_embd.weight", 0u64),
        ("blk.0.attn_q.weight", 32),
        ("blk.1.attn_q.weight", 64),
    ] {
        text(&mut out, name);
        out.extend(1u32.to_le_bytes());
        out.extend(8u64.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.extend(offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0xa5);
    }
    for i in 0..96 {
        out.push(i as u8);
    }
    out
}
fn temp() -> PathBuf {
    std::env::temp_dir().join(format!(
        "gguf-chunker-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}
#[test]
fn byte_identical_split_merge_even_with_small_chunks() {
    let dir = temp();
    fs::create_dir_all(&dir).unwrap();
    let original = fixture();
    let source = dir.join("model.gguf");
    fs::write(&source, &original).unwrap();
    let chunks = dir.join("chunks");
    let manifest = split(&source, &chunks, 17).unwrap();
    assert!(manifest.chunks.len() > 5);
    assert!(manifest.chunks.iter().all(|c| c.byte_size <= 17));
    assert!(manifest.chunks.iter().any(|c| c.role == "layer"));
    let output = dir.join("restored.gguf");
    merge(&chunks, &output).unwrap();
    assert_eq!(fs::read(output).unwrap(), original);
    fs::remove_dir_all(dir).unwrap();
}
#[test]
fn corrupted_chunk_is_rejected() {
    let dir = temp();
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("model.gguf");
    fs::write(&source, fixture()).unwrap();
    let chunks = dir.join("chunks");
    let manifest = split(&source, &chunks, 128).unwrap();
    let file = chunks.join(&manifest.chunks[0].file_name);
    let mut bytes = fs::read(&file).unwrap();
    bytes[0] ^= 1;
    fs::write(file, bytes).unwrap();
    assert!(merge(&chunks, &dir.join("restored.gguf")).is_err());
    fs::remove_dir_all(dir).unwrap();
}
