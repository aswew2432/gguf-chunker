//! Budgeted mmap cache for split files. Not wired to llama.cpp inference.
use crate::{ranking, split::Manifest};
use memmap2::{Mmap, MmapOptions};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

struct Mapping {
    map: Mmap,
}
/// Retains a mapping until dropped; eviction cannot remove an in-use mapping.
pub struct ChunkLease(Arc<Mapping>);
impl ChunkLease {
    pub fn bytes(&self) -> &[u8] {
        &self.0.map
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    /// Chunk IDs requested synchronously when absent, in request order.
    pub demand_miss_log: Vec<usize>,
    pub evictions: u64,
    /// Sum of mapped file sizes, not physical RSS or guaranteed resident memory.
    pub mapped_bytes: u64,
    pub loaded_chunks: Vec<usize>,
    pub load_times: HashMap<usize, Duration>,
}
struct Resident {
    mapping: Arc<Mapping>,
    tick: u64,
}
struct Inner {
    entries: HashMap<usize, Resident>,
    tick: u64,
    stats: Stats,
}
/// A single mutex serializes loads and eviction; readers hold independent leases after loading.
pub struct ChunkCache {
    dir: PathBuf,
    manifest: Manifest,
    budget: u64,
    inner: Mutex<Inner>,
}
impl ChunkCache {
    pub fn open(dir: &Path, budget: u64) -> io::Result<Self> {
        if budget == 0 {
            return Err(invalid("RAM budget must be positive"));
        }
        let manifest = ranking::load(dir)?;
        let cache = Self {
            dir: dir.to_path_buf(),
            manifest,
            budget,
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                tick: 0,
                stats: Stats::default(),
            }),
        };
        let mut initial: Vec<usize> = cache
            .manifest
            .chunks
            .iter()
            .filter(|c| c.pinned)
            .map(|c| c.id)
            .collect();
        initial.extend(
            ranking::ordered(&cache.manifest)
                .iter()
                .filter(|c| !c.pinned)
                .map(|c| c.id),
        );
        // Pinned chunks must fit together; non-pinned chunks fill only free space, in priority order.
        let pinned_size =
            cache
                .manifest
                .chunks
                .iter()
                .filter(|c| c.pinned)
                .try_fold(0u64, |sum, c| {
                    sum.checked_add(c.byte_size)
                        .ok_or_else(|| invalid("pinned size overflow"))
                })?;
        if pinned_size > budget {
            return Err(invalid("pinned chunks exceed RAM budget"));
        }
        for id in initial {
            let size = cache.manifest.chunks[id].byte_size;
            if cache.stats().mapped_bytes <= budget.saturating_sub(size) {
                drop(cache.get(id)?);
            }
        }
        // Preloading is not a runtime cache hit or miss.
        let mut inner = cache
            .inner
            .lock()
            .map_err(|_| invalid("cache lock poisoned"))?;
        inner.stats.hits = 0;
        inner.stats.misses = 0;
        inner.stats.demand_miss_log.clear();
        drop(inner);
        Ok(cache)
    }
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    pub fn budget(&self) -> u64 {
        self.budget
    }
    pub fn stats(&self) -> Stats {
        let inner = self.inner.lock().expect("cache lock poisoned");
        let mut stats = inner.stats.clone();
        stats.loaded_chunks = inner.entries.keys().copied().collect();
        stats.loaded_chunks.sort_unstable();
        stats
    }
    /// Block until this chunk is mapped; record demand misses even if loading fails.
    pub fn get(&self, id: usize) -> io::Result<ChunkLease> {
        self.acquire(id, true)
    }
    /// Background loading does not count as a demand miss.
    pub fn prefetch(&self, id: usize) -> io::Result<()> {
        drop(self.acquire(id, false)?);
        Ok(())
    }
    fn acquire(&self, id: usize, demand: bool) -> io::Result<ChunkLease> {
        let chunk = self
            .manifest
            .chunks
            .get(id)
            .ok_or_else(|| invalid("unknown chunk id"))?;
        if chunk.byte_size > self.budget {
            return Err(invalid("chunk exceeds RAM budget"));
        }
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| invalid("cache lock poisoned"))?;
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        if let Some(entry) = inner.entries.get_mut(&id) {
            entry.tick = tick;
            let lease = ChunkLease(Arc::clone(&entry.mapping));
            inner.stats.hits += 1;
            return Ok(lease);
        }
        inner.stats.misses += 1;
        if demand {
            inner.stats.demand_miss_log.push(id);
        }
        // Do not evict anything if the file is missing or corrupt.
        let start = Instant::now();
        let file = File::open(self.dir.join(&chunk.file_name))?;
        if file.metadata()?.len() != chunk.byte_size || chunk.byte_size == 0 {
            return Err(invalid(format!("chunk {id} size mismatch")));
        }
        // SAFETY: the file is opened read-only, is nonempty and remains open during mmap creation.
        let map = unsafe { MmapOptions::new().map(&file)? };
        let sha = format!("{:x}", Sha256::digest(&map[..]));
        if sha != chunk.sha256 {
            return Err(invalid(format!("chunk {id} hash mismatch")));
        }
        hint_prefetch(&map);
        while inner.stats.mapped_bytes > self.budget - chunk.byte_size {
            let victim = inner
                .entries
                .iter()
                .filter(|(index, entry)| {
                    !self.manifest.chunks[**index].pinned && Arc::strong_count(&entry.mapping) == 1
                })
                .min_by_key(|(_, entry)| entry.tick)
                .map(|(id, _)| *id);
            let Some(victim) = victim else {
                return Err(invalid("RAM budget exhausted by pinned or in-use chunks"));
            };
            let removed = inner.entries.remove(&victim).expect("victim exists");
            inner.stats.mapped_bytes -= removed.mapping.map.len() as u64;
            inner.stats.evictions += 1;
        }
        let mapping = Arc::new(Mapping { map });
        inner.stats.mapped_bytes += chunk.byte_size;
        inner.stats.load_times.insert(id, start.elapsed());
        inner.entries.insert(
            id,
            Resident {
                mapping: Arc::clone(&mapping),
                tick,
            },
        );
        Ok(ChunkLease(mapping))
    }
}
#[cfg(target_os = "linux")]
fn hint_prefetch(map: &Mmap) {
    // Best effort; the kernel can still reclaim pages. mmap base is page-aligned.
    unsafe {
        libc::madvise(
            map.as_ptr().cast_mut().cast(),
            map.len(),
            libc::MADV_WILLNEED,
        );
    }
}
#[cfg(windows)]
fn hint_prefetch(map: &Mmap) {
    use windows_sys::Win32::System::{
        Memory::{PrefetchVirtualMemory, WIN32_MEMORY_RANGE_ENTRY},
        Threading::GetCurrentProcess,
    };
    let range = WIN32_MEMORY_RANGE_ENTRY {
        VirtualAddress: map.as_ptr().cast_mut().cast(),
        NumberOfBytes: map.len(),
    };
    // Best effort; not a physical-memory reservation.
    unsafe {
        PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
    }
}
#[cfg(not(any(target_os = "linux", windows)))]
fn hint_prefetch(_map: &Mmap) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::split::Chunk;
    use std::{
        fs,
        sync::atomic::{AtomicUsize, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };
    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);
    fn fixture(pin: Option<usize>) -> (PathBuf, Vec<Vec<u8>>) {
        let dir = std::env::temp_dir().join(format!(
            "gguf-cache-{}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let data = vec![b"aaaa".to_vec(), b"bbbb".to_vec(), b"cccc".to_vec()];
        let chunks = data
            .iter()
            .enumerate()
            .map(|(id, bytes)| {
                let file_name = format!("chunk-{id:06}.bin");
                fs::write(dir.join(&file_name), bytes).unwrap();
                Chunk {
                    id,
                    file_name,
                    byte_size: 4,
                    tensor_names: vec![],
                    layer_index: Some(id as u32),
                    role: "layer".into(),
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                    priority_score: 3 - id as i64,
                    original_offset: (id * 4) as u64,
                    pinned: pin == Some(id),
                    profile_hits: 0,
                }
            })
            .collect();
        let manifest = Manifest {
            format_version: 1,
            original_size: 12,
            original_sha256: String::new(),
            metadata: vec![],
            tensors: vec![],
            chunks,
        };
        fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
        (dir, data)
    }
    #[test]
    fn lru_and_active_leases() {
        let (dir, data) = fixture(None);
        let cache = ChunkCache::open(&dir, 8).unwrap();
        assert_eq!(cache.stats().loaded_chunks, [0, 1]);
        let lease = cache.get(0).unwrap();
        assert_eq!(lease.bytes(), data[0]);
        cache.get(2).unwrap(); // evicts 1, not 0 (recently used and held)
        assert_eq!(cache.stats().loaded_chunks, [0, 2]);
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().demand_miss_log, [2]);
        assert_eq!(cache.stats().evictions, 1);
        drop(lease);
        drop(cache);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn pinned_and_in_use_cannot_be_evicted() {
        let (dir, _) = fixture(Some(0));
        let cache = ChunkCache::open(&dir, 8).unwrap();
        let in_use = cache.get(1).unwrap();
        assert!(cache.get(2).is_err());
        assert_eq!(cache.stats().loaded_chunks, [0, 1]);
        drop(in_use);
        cache.get(2).unwrap();
        assert_eq!(cache.stats().loaded_chunks, [0, 2]);
        drop(cache);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn prefetch_order_and_demand_miss_path() {
        use crate::prefetch::Prefetcher;
        let (dir, _) = fixture(None);
        let cache = Arc::new(ChunkCache::open(&dir, 8).unwrap());
        let current = cache.get(0).unwrap();
        let prefetch = Prefetcher::new(Arc::clone(&cache)).unwrap();
        prefetch.after_layer(0).unwrap();
        prefetch.flush().unwrap();
        assert_eq!(
            prefetch
                .attempts()
                .iter()
                .map(|(id, _)| *id)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(prefetch.attempts().iter().all(|(_, result)| result.is_ok()));
        assert_eq!(cache.stats().loaded_chunks, [0, 2]);
        drop(current);
        cache.get(1).unwrap(); // previously evicted: synchronous miss and reload
        assert_eq!(cache.stats().demand_miss_log, [1]);
        drop(prefetch);
        drop(cache);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn corrupt_chunk_rejected_before_eviction() {
        let (dir, _) = fixture(None);
        let cache = ChunkCache::open(&dir, 4).unwrap();
        fs::write(dir.join("chunk-000001.bin"), b"xxxx").unwrap();
        assert!(cache
            .get(1)
            .err()
            .unwrap()
            .to_string()
            .contains("hash mismatch"));
        assert_eq!(cache.stats().loaded_chunks, [0]);
        drop(cache);
        fs::remove_dir_all(dir).unwrap();
    }
}
