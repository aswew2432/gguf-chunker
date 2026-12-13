//! Byte-preserving partition of GGUF into logical tensor groups.
//! No assumption about GGML tensor sizes is required: each span ends at the next tensor offset.
use crate::{Gguf, Metadata, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: usize,
    pub file_name: String,
    pub byte_size: u64,
    pub tensor_names: Vec<String>,
    pub layer_index: Option<u32>,
    pub role: String,
    pub sha256: String,
    pub priority_score: i64,
    #[serde(default)]
    pub pinned: bool,
    /// Dense generated-token layer passes from profile; not measured expert routing.
    #[serde(default)]
    pub profile_hits: u64,
    /// Absolute original-file byte offset.
    pub original_offset: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub original_size: u64,
    pub original_sha256: String,
    pub metadata: Vec<Metadata>,
    pub tensors: Vec<Tensor>,
    pub chunks: Vec<Chunk>,
}
fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn digest(reader: &mut File) -> io::Result<String> {
    reader.seek(SeekFrom::Start(0))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn group(name: &str) -> (String, Option<u32>, i64) {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((number, suffix)) = rest.split_once('.') {
            if let Ok(layer) = number.parse::<u32>() {
                // Only tensors whose *names* identify an individual expert can be isolated.
                for marker in ["ffn_gate_exps.", "ffn_up_exps.", "ffn_down_exps."] {
                    if let Some(expert) = suffix
                        .strip_prefix(marker)
                        .and_then(|s| s.split('.').next())
                    {
                        if let Ok(expert) = expert.parse::<u32>() {
                            return (
                                format!("expert:{layer}:{expert}"),
                                Some(layer),
                                500_000 - i64::from(layer),
                            );
                        }
                    }
                }
                return (
                    format!("layer:{layer}"),
                    Some(layer),
                    500_000 - i64::from(layer),
                );
            }
        }
    }
    let role = if name.starts_with("token_embd.")
        || name.starts_with("output.")
        || name.starts_with("output_norm.")
    {
        "core"
    } else {
        "shared"
    };
    (
        role.to_owned(),
        None,
        if role == "core" { 1_000_000 } else { 750_000 },
    )
}
type Span = (u64, u64, Vec<String>, String, Option<u32>, i64);

fn emit(
    input: &mut File,
    out_dir: &Path,
    chunks: &mut Vec<Chunk>,
    start: u64,
    size: u64,
    span: &Span,
) -> io::Result<()> {
    let (_, _, names, role, layer, priority) = span;
    let id = chunks.len();
    let file_name = format!("chunk-{id:06}.bin");
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_dir.join(&file_name))?;
    input.seek(SeekFrom::Start(start))?;
    let mut range = input.take(size);
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut copied = 0u64;
    loop {
        let count = range.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        output.write_all(&buffer[..count])?;
        hash.update(&buffer[..count]);
        copied += count as u64;
    }
    if copied != size {
        return Err(invalid("source file changed during split"));
    }
    chunks.push(Chunk {
        id,
        file_name,
        byte_size: size,
        tensor_names: names.clone(),
        layer_index: *layer,
        role: role.split(':').next().unwrap_or(role).to_owned(),
        sha256: format!("{:x}", hash.finalize()),
        priority_score: *priority,
        pinned: false,
        profile_hits: 0,
        original_offset: start,
    });
    Ok(())
}
/// Split byte ranges, not decoded values. Adjacent tensors of the same logical role share a chunk.
/// Oversized spans are subdivided, including a single large tensor.
pub fn split(input_path: &Path, out_dir: &Path, max_chunk: u64) -> io::Result<Manifest> {
    if max_chunk == 0 {
        return Err(invalid("max chunk must be positive"));
    }
    let model = Gguf::open(input_path).map_err(|e| invalid(e.to_string()))?;
    fs::create_dir_all(out_dir)?;
    if out_dir.join("manifest.json").exists() {
        return Err(invalid("manifest already exists"));
    }
    let mut input = File::open(input_path)?;
    let original_sha256 = digest(&mut input)?;
    let mut ordered = model.tensors.clone();
    ordered.sort_by_key(|t| t.offset);
    let header_size = if ordered.is_empty() {
        model.file_size
    } else {
        model.data_offset
    };
    let mut spans = vec![(
        0,
        header_size,
        Vec::new(),
        "header".to_owned(),
        None,
        1_000_001,
    )];
    for (index, tensor) in ordered.iter().enumerate() {
        let start = model
            .data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| invalid("offset overflow"))?;
        let end = if let Some(next) = ordered.get(index + 1) {
            model
                .data_offset
                .checked_add(next.offset)
                .ok_or_else(|| invalid("offset overflow"))?
        } else {
            model.file_size
        };
        if end <= start {
            return Err(invalid("duplicate or reversed tensor offsets"));
        }
        let (role, layer, priority) = group(&tensor.name);
        spans.push((
            start,
            end - start,
            vec![tensor.name.clone()],
            role,
            layer,
            priority,
        ));
    }
    let mut chunks = Vec::new();
    // Merge adjacent equal-role spans only when their *combined* size fits.
    let mut pending: Option<Span> = None;
    for (start, size, names, role, layer, priority) in spans {
        if let Some((_, psize, pnames, prole, player, _)) = &mut pending {
            if *prole == role && *player == layer && *psize <= max_chunk.saturating_sub(size) {
                *psize += size;
                pnames.extend(names);
                continue;
            }
            write_span(
                &mut input,
                out_dir,
                &mut chunks,
                &pending.take().unwrap(),
                max_chunk,
            )?;
        }
        pending = Some((start, size, names, role, layer, priority));
    }
    if let Some(span) = pending {
        write_span(&mut input, out_dir, &mut chunks, &span, max_chunk)?;
    }
    if digest(&mut input)? != original_sha256 {
        return Err(invalid("source file changed during split"));
    }
    let manifest = Manifest {
        format_version: 1,
        original_size: model.file_size,
        original_sha256,
        metadata: model.metadata,
        tensors: model.tensors,
        chunks,
    };
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(out_dir.join("manifest.json"))?;
    serde_json::to_writer_pretty(&mut file, &manifest).map_err(|e| invalid(e.to_string()))?;
    file.write_all(b"\n")?;
    Ok(manifest)
}
fn write_span(
    input: &mut File,
    dir: &Path,
    chunks: &mut Vec<Chunk>,
    span: &Span,
    max: u64,
) -> io::Result<()> {
    let (start, size, _, _, _, _) = span;
    let mut at = 0;
    while at < *size {
        let length = (*size - at).min(max);
        emit(input, dir, chunks, start + at, length, span)?;
        at += length;
    }
    Ok(())
}
/// Verify every chunk and the final original hash; never accept paths supplied by a manifest.
pub fn merge(dir: &Path, output: &Path) -> io::Result<()> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join("manifest.json"))?)
        .map_err(|e| invalid(e.to_string()))?;
    if manifest.format_version != 1 {
        return Err(invalid("unsupported manifest version"));
    }
    let mut result = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    let mut offset = 0u64;
    let mut hash = Sha256::new();
    for (id, chunk) in manifest.chunks.iter().enumerate() {
        if chunk.id != id
            || chunk.file_name != format!("chunk-{id:06}.bin")
            || chunk.original_offset != offset
            || chunk.byte_size == 0
        {
            return Err(invalid("invalid chunk order, name or offset"));
        }
        offset = offset
            .checked_add(chunk.byte_size)
            .ok_or_else(|| invalid("size overflow"))?;
        if offset > manifest.original_size {
            return Err(invalid("chunk exceeds original size"));
        }
        let mut source = File::open(dir.join(&chunk.file_name))?;
        if source.metadata()?.len() != chunk.byte_size {
            return Err(invalid(format!("chunk {id} size mismatch")));
        }
        let mut chunk_hash = Sha256::new();
        let mut buffer = [0u8; 64 * 1024];
        loop {
            let count = source.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            chunk_hash.update(&buffer[..count]);
            hash.update(&buffer[..count]);
            result.write_all(&buffer[..count])?;
        }
        if format!("{:x}", chunk_hash.finalize()) != chunk.sha256 {
            return Err(invalid(format!("chunk {id} hash mismatch")));
        }
    }
    if offset != manifest.original_size
        || format!("{:x}", hash.finalize()) != manifest.original_sha256
    {
        return Err(invalid("reconstructed file hash or size mismatch"));
    }
    Ok(())
}
