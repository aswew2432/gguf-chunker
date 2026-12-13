//! Bounded GGUF v3 parser. Tensor payloads are never read into memory.
use serde::{Deserialize, Serialize};
use std::{
    fmt,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

pub mod inference;
pub mod loader;
pub mod prefetch;
pub mod profile;
pub mod ranking;
pub mod server;
pub mod split;

const MAX_STRING: u64 = 16 * 1024 * 1024;
const MAX_ITEMS: u64 = 1_000_000;
const MAX_DEPTH: usize = 8;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Invalid(String),
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "GGUF I/O: {e}"),
            Self::Invalid(e) => write!(f, "invalid GGUF: {e}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}
type Result<T> = std::result::Result<T, Error>;
fn bad(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metadata {
    pub key: String,
    pub value: Value,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub ggml_type: u32,
    /// Offset relative to the beginning of the aligned data section.
    pub offset: u64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<Metadata>,
    pub tensors: Vec<Tensor>,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
}
impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::read(File::open(path)?)
    }
    pub fn read<R: Read + Seek>(mut reader: R) -> Result<Self> {
        let size = reader.seek(SeekFrom::End(0))?;
        reader.seek(SeekFrom::Start(0))?;
        let mut magic = [0; 4];
        reader.read_exact(&mut magic)?;
        if &magic == b"FUGG" {
            return Err(bad("big-endian GGUF is not supported"));
        }
        if &magic != b"GGUF" {
            return Err(bad("wrong magic (expected GGUF)"));
        }
        let version = u32le(&mut reader)?;
        if version != 3 {
            return Err(bad(format!(
                "unsupported GGUF version {version}; expected 3"
            )));
        }
        let count = bounded(u64le(&mut reader)?, MAX_ITEMS, "tensor count")?;
        let nmeta = bounded(u64le(&mut reader)?, MAX_ITEMS, "metadata count")?;
        let mut metadata = Vec::new();
        let mut alignment = 32u64;
        for _ in 0..nmeta {
            let key = string(&mut reader)?;
            let kind = u32le(&mut reader)?;
            let value = value(&mut reader, kind, 0)?;
            if key == "general.alignment" {
                if let Value::U32(a) = value {
                    alignment = u64::from(a);
                } else {
                    return Err(bad("general.alignment must be u32"));
                }
            }
            if metadata.iter().any(|m: &Metadata| m.key == key) {
                return Err(bad(format!("duplicate metadata key {key}")));
            }
            metadata.push(Metadata { key, value });
        }
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 1 << 20 {
            return Err(bad(
                "alignment must be a power of two between 1 and 1048576",
            ));
        }
        let mut tensors = Vec::new();
        for _ in 0..count {
            let name = string(&mut reader)?;
            let rank = bounded(u32le(&mut reader)? as u64, 4, "tensor rank")?;
            let mut dimensions = Vec::new();
            for _ in 0..rank {
                dimensions.push(u64le(&mut reader)?);
            }
            let ggml_type = u32le(&mut reader)?;
            let offset = u64le(&mut reader)?;
            if offset % alignment != 0 {
                return Err(bad(format!("unaligned tensor {name}")));
            }
            if tensors.iter().any(|t: &Tensor| t.name == name) {
                return Err(bad(format!("duplicate tensor {name}")));
            }
            tensors.push(Tensor {
                name,
                dimensions,
                ggml_type,
                offset,
            });
        }
        let pos = reader.stream_position()?;
        let data_offset = pos
            .checked_add(alignment - 1)
            .ok_or_else(|| bad("data offset overflow"))?
            & !(alignment - 1);
        if data_offset > size {
            return Err(bad("truncated data section"));
        }
        for tensor in &tensors {
            if tensor.offset >= size - data_offset {
                return Err(bad(format!("tensor {} points outside file", tensor.name)));
            }
        }
        Ok(Self {
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size: size,
        })
    }
}
fn bounded(n: u64, max: u64, label: &str) -> Result<usize> {
    if n > max {
        Err(bad(format!("{label} exceeds limit {max}")))
    } else {
        Ok(n as usize)
    }
}
fn bytes<R: Read>(r: &mut R, n: usize) -> Result<Vec<u8>> {
    let mut out = vec![0; n];
    r.read_exact(&mut out)?;
    Ok(out)
}
fn u16le<R: Read>(r: &mut R) -> Result<u16> {
    Ok(u16::from_le_bytes(bytes(r, 2)?.try_into().unwrap()))
}
fn u32le<R: Read>(r: &mut R) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes(r, 4)?.try_into().unwrap()))
}
fn u64le<R: Read>(r: &mut R) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes(r, 8)?.try_into().unwrap()))
}
fn string<R: Read>(r: &mut R) -> Result<String> {
    let len = bounded(u64le(r)?, MAX_STRING, "string length")?;
    String::from_utf8(bytes(r, len)?).map_err(|_| bad("invalid UTF-8 string"))
}
fn value<R: Read>(r: &mut R, kind: u32, depth: usize) -> Result<Value> {
    if depth > MAX_DEPTH {
        return Err(bad("array nesting too deep"));
    }
    Ok(match kind {
        0 => Value::U8(bytes(r, 1)?[0]),
        1 => Value::I8(bytes(r, 1)?[0] as i8),
        2 => Value::U16(u16le(r)?),
        3 => Value::I16(u16le(r)? as i16),
        4 => Value::U32(u32le(r)?),
        5 => Value::I32(u32le(r)? as i32),
        6 => Value::F32(f32::from_bits(u32le(r)?)),
        7 => match bytes(r, 1)?[0] {
            0 => Value::Bool(false),
            1 => Value::Bool(true),
            _ => return Err(bad("invalid boolean")),
        },
        8 => Value::String(string(r)?),
        9 => {
            let element = u32le(r)?;
            if element == 9 {
                return Err(bad("nested GGUF arrays are not permitted"));
            }
            if element > 12 {
                return Err(bad(format!("unknown array element type {element}")));
            }
            let len = bounded(u64le(r)?, MAX_ITEMS, "array length")?;
            let mut items = Vec::new();
            for _ in 0..len {
                items.push(value(r, element, depth + 1)?);
            }
            Value::Array(items)
        }
        10 => Value::U64(u64le(r)?),
        11 => Value::I64(u64le(r)? as i64),
        12 => Value::F64(f64::from_bits(u64le(r)?)),
        _ => return Err(bad(format!("unknown metadata type {kind}"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn text(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    fn fixture() -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        text(&mut b, "general.alignment");
        b.extend(4u32.to_le_bytes());
        b.extend(32u32.to_le_bytes());
        text(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        text(&mut b, "llama");
        text(&mut b, "blk.0.attn_q.weight");
        b.extend(2u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend([0u8; 32]);
        b
    }
    #[test]
    fn parses_fixture() {
        let data = fixture();
        let parsed = Gguf::read(Cursor::new(&data)).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.tensors[0].dimensions, [2, 4]);
        assert_eq!(parsed.metadata[1].value, Value::String("llama".into()));
        assert_eq!(parsed.file_size, data.len() as u64);
    }
    #[test]
    fn rejects_corruption() {
        let data = fixture();
        for len in [0, 4, 12, 60] {
            assert!(
                Gguf::read(Cursor::new(&data[..len])).is_err(),
                "length {len}"
            );
        }
        let mut wrong = data.clone();
        wrong[..4].copy_from_slice(b"FUGG");
        assert!(Gguf::read(Cursor::new(wrong))
            .unwrap_err()
            .to_string()
            .contains("big-endian"));
        let mut wrong = data;
        wrong[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(Gguf::read(Cursor::new(wrong)).is_err());
    }
}
