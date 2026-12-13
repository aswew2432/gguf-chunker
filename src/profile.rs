//! Dense-only generated-token pass estimates, not chunked inference or MoE router tracing.
use crate::{
    inference::{self, Options},
    ranking,
    split::Manifest,
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::Read,
    path::Path,
};

fn unsupported(manifest: &Manifest) -> bool {
    manifest.chunks.iter().any(|chunk| {
        chunk.role == "expert"
            || chunk
                .tensor_names
                .iter()
                .any(|name| name.contains("_exps.") || name.contains("experts."))
    }) || manifest
        .metadata
        .iter()
        .any(|meta| meta.key.ends_with(".expert_count") || meta.key.ends_with(".n_expert"))
}
/// Each dense layer and shared/core tensor participates in every generated token.
/// This excludes prompt prefill; it does not measure page faults or expert routing.
pub fn record_dense_passes(manifest: &mut Manifest, generated_tokens: u64) -> Result<(), String> {
    if unsupported(manifest) {
        return Err(
            "MoE expert routing cannot be profiled before the Stage 5 tensor provider exists"
                .into(),
        );
    }
    for chunk in &mut manifest.chunks {
        if ["core", "shared", "layer"].contains(&chunk.role.as_str()) {
            chunk.profile_hits = chunk
                .profile_hits
                .checked_add(generated_tokens)
                .ok_or("profile count overflow")?;
        }
    }
    Ok(())
}
/// Runs real prompts with the *normal* mmap backend, then records logically required dense passes.
/// Expert access frequencies require Stage 5 and are explicitly unsupported here.
pub fn run(dir: &Path, model: &Path, prompts: &Path, max_tokens: u32) -> Result<Manifest, String> {
    let mut manifest = ranking::load(dir).map_err(|e| e.to_string())?;
    if unsupported(&manifest) {
        return Err("MoE expert routing cannot be profiled before Stage 5".into());
    }
    if !(1..=4096).contains(&max_tokens) {
        return Err("max-tokens must be between 1 and 4096".into());
    }
    let content = fs::read_to_string(prompts).map_err(|e| e.to_string())?;
    let prompts: Vec<_> = content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if prompts.is_empty() {
        return Err("prompt file must contain nonempty lines".into());
    }
    if !model.is_file() {
        return Err("model file does not exist".into());
    }
    let mut file = File::open(model).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() != manifest.original_size {
        return Err("model does not match the split manifest size".into());
    }
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    if format!("{:x}", hash.finalize()) != manifest.original_sha256 {
        return Err("model does not match the split manifest SHA-256".into());
    }
    for prompt in prompts {
        let mut tokens = 0u64;
        inference::generate_stream(
            model,
            prompt,
            Options {
                max_tokens,
                ..Default::default()
            },
            &std::sync::atomic::AtomicBool::new(false),
            |_| {
                tokens += 1;
                true
            },
        )?;
        record_dense_passes(&mut manifest, tokens)?;
    }
    // Equal layer counts preserve the static core-then-layer order. User reorder/pins survive.
    ranking::save(dir, &manifest).map_err(|e| e.to_string())?;
    Ok(manifest)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::Chunk;
    fn chunk(id: usize, role: &str, layer: Option<u32>) -> Chunk {
        Chunk {
            id,
            role: role.into(),
            layer_index: layer,
            file_name: format!("chunk-{id:06}.bin"),
            tensor_names: vec![],
            byte_size: 4,
            sha256: String::new(),
            priority_score: 10 - id as i64,
            original_offset: id as u64 * 4,
            pinned: id == 1,
            profile_hits: 0,
        }
    }
    fn fixture() -> Manifest {
        Manifest {
            format_version: 1,
            original_size: 12,
            original_sha256: String::new(),
            metadata: vec![],
            tensors: vec![],
            chunks: vec![
                chunk(0, "core", None),
                chunk(1, "layer", Some(0)),
                chunk(2, "layer", Some(1)),
            ],
        }
    }
    #[test]
    fn dense_counts_preserve_order_and_pin() {
        let mut manifest = fixture();
        record_dense_passes(&mut manifest, 3).unwrap();
        record_dense_passes(&mut manifest, 2).unwrap();
        assert_eq!(
            manifest
                .chunks
                .iter()
                .map(|c| c.profile_hits)
                .collect::<Vec<_>>(),
            [5, 5, 5]
        );
        assert_eq!(
            ranking::ordered(&manifest)
                .iter()
                .map(|c| c.id)
                .collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert!(manifest.chunks[1].pinned);
    }
    #[test]
    fn rejects_expert_routing_without_provider() {
        let mut manifest = fixture();
        manifest.chunks[2].role = "expert".into();
        assert!(record_dense_passes(&mut manifest, 1).is_err());
        assert!(manifest.chunks.iter().all(|c| c.profile_hits == 0));
    }
}
