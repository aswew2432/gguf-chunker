//! Persistent user-controlled chunk priority; ranking is metadata, not inference scheduling.
use crate::split::{Chunk, Manifest};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::Path,
};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Descending priority; the stable ID breaks ties and makes ranking reproducible.
pub fn ordered(manifest: &Manifest) -> Vec<&Chunk> {
    let mut chunks: Vec<_> = manifest.chunks.iter().collect();
    chunks.sort_by(|a, b| {
        b.priority_score
            .cmp(&a.priority_score)
            .then(a.id.cmp(&b.id))
    });
    chunks
}

pub fn load(dir: &Path) -> io::Result<Manifest> {
    let manifest: Manifest = serde_json::from_reader(File::open(dir.join("manifest.json"))?)
        .map_err(|e| invalid(e.to_string()))?;
    if manifest.format_version != 1 || manifest.chunks.iter().enumerate().any(|(id, c)| c.id != id)
    {
        return Err(invalid("unsupported or corrupt chunk manifest"));
    }
    Ok(manifest)
}

/// Make the requested chunk the immediate predecessor of `before` in priority order.
pub fn move_before(manifest: &mut Manifest, id: usize, before: usize) -> io::Result<()> {
    if id == before || id >= manifest.chunks.len() || before >= manifest.chunks.len() {
        return Err(invalid("invalid chunk id or target"));
    }
    let mut ids: Vec<usize> = ordered(manifest).iter().map(|c| c.id).collect();
    ids.retain(|&item| item != id);
    let position = ids
        .iter()
        .position(|&item| item == before)
        .ok_or_else(|| invalid("missing target"))?;
    ids.insert(position, id);
    let count = i64::try_from(ids.len()).map_err(|_| invalid("too many chunks"))?;
    for (index, chunk_id) in ids.into_iter().enumerate() {
        manifest.chunks[chunk_id].priority_score = count - index as i64;
    }
    Ok(())
}

pub fn pin(manifest: &mut Manifest, id: usize, pinned: bool) -> io::Result<()> {
    let chunk = manifest
        .chunks
        .get_mut(id)
        .ok_or_else(|| invalid("unknown chunk id"))?;
    chunk.pinned = pinned;
    Ok(())
}

/// Write a complete new manifest before replacing the old one. On Windows the replacement
/// needs a remove/rename pair, so interruption in that narrow window can leave the .new file.
pub fn save(dir: &Path, manifest: &Manifest) -> io::Result<()> {
    let temporary = dir.join("manifest.json.new");
    let path = dir.join("manifest.json");
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| {
        serde_json::to_writer_pretty(&mut file, manifest).map_err(|e| invalid(e.to_string()))?;
        file.write_all(b"\n")?;
        file.sync_all()
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&temporary);
        return Err(error);
    }
    drop(file);
    #[cfg(windows)]
    fs::remove_file(&path)?;
    fs::rename(temporary, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Manifest {
        let chunk = |id, role: &str, layer, priority| Chunk {
            id,
            file_name: format!("chunk-{id:06}.bin"),
            byte_size: 1,
            tensor_names: vec![],
            layer_index: layer,
            role: role.into(),
            sha256: String::new(),
            priority_score: priority,
            original_offset: id as u64,
            pinned: false,
            profile_hits: 0,
        };
        Manifest {
            format_version: 1,
            original_size: 4,
            original_sha256: String::new(),
            metadata: vec![],
            tensors: vec![],
            chunks: vec![
                chunk(0, "core", None, 900),
                chunk(1, "layer", Some(0), 800),
                chunk(2, "layer", Some(1), 799),
                chunk(3, "expert", Some(1), 799),
            ],
        }
    }
    #[test]
    fn static_order_pin_and_manual_move() {
        let mut manifest = example();
        assert_eq!(
            ordered(&manifest).iter().map(|c| c.id).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        pin(&mut manifest, 3, true).unwrap();
        move_before(&mut manifest, 3, 1).unwrap();
        assert_eq!(
            ordered(&manifest).iter().map(|c| c.id).collect::<Vec<_>>(),
            [0, 3, 1, 2]
        );
        assert!(manifest.chunks[3].pinned);
        assert!(move_before(&mut manifest, 7, 0).is_err());
    }
    #[test]
    fn serialized_pin_defaults_to_false_for_old_manifests() {
        let mut value = serde_json::to_value(example()).unwrap();
        for chunk in value["chunks"].as_array_mut().unwrap() {
            chunk.as_object_mut().unwrap().remove("pinned");
        }
        let loaded: Manifest = serde_json::from_value(value).unwrap();
        assert!(loaded.chunks.iter().all(|c| !c.pinned));
    }
}
