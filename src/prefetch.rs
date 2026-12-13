//! Ordered, best-effort background prefetch for adjacent dense layers.
use crate::loader::ChunkCache;
use std::{
    io,
    sync::{
        mpsc::{self, Sender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
};

enum Command {
    Load(usize),
    Barrier(Sender<()>),
    Shutdown,
}
type Attempts = Arc<Mutex<Vec<(usize, Result<(), String>)>>>;

/// Worker owns only an Arc to the cache; dropping the queue joins the worker.
pub struct Prefetcher {
    cache: Arc<ChunkCache>,
    sender: Sender<Command>,
    worker: Option<JoinHandle<()>>,
    attempts: Attempts,
}
impl Prefetcher {
    pub fn new(cache: Arc<ChunkCache>) -> io::Result<Self> {
        let (sender, receiver) = mpsc::channel();
        let attempts = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&attempts);
        let worker_cache = Arc::clone(&cache);
        let worker = thread::Builder::new()
            .name("gguf-prefetch".into())
            .spawn(move || {
                while let Ok(command) = receiver.recv() {
                    match command {
                        Command::Load(id) => {
                            let result = worker_cache.prefetch(id).map_err(|e| e.to_string());
                            if let Ok(mut log) = seen.lock() {
                                log.push((id, result));
                            }
                        }
                        Command::Barrier(reply) => {
                            let _ = reply.send(());
                        }
                        Command::Shutdown => break,
                    }
                }
            })?;
        Ok(Self {
            cache,
            sender,
            worker: Some(worker),
            attempts,
        })
    }
    /// Queue all layer chunks for N+1, then N+2. Expert chunks are not routed here.
    pub fn after_layer(&self, layer: u32) -> io::Result<()> {
        for next in [layer.checked_add(1), layer.checked_add(2)]
            .into_iter()
            .flatten()
        {
            for chunk in &self.cache.manifest().chunks {
                if chunk.layer_index == Some(next) && chunk.role == "layer" {
                    self.sender
                        .send(Command::Load(chunk.id))
                        .map_err(|_| io::Error::other("prefetch worker stopped"))?;
                }
            }
        }
        Ok(())
    }
    /// Wait for all previously queued prefetch operations (also useful for tests and stats).
    pub fn flush(&self) -> io::Result<()> {
        let (reply, done) = mpsc::channel();
        self.sender
            .send(Command::Barrier(reply))
            .map_err(|_| io::Error::other("prefetch worker stopped"))?;
        done.recv()
            .map_err(|_| io::Error::other("prefetch worker stopped"))
    }
    pub fn attempts(&self) -> Vec<(usize, Result<(), String>)> {
        self.attempts
            .lock()
            .expect("prefetch log lock poisoned")
            .clone()
    }
}
impl Drop for Prefetcher {
    fn drop(&mut self) {
        let _ = self.sender.send(Command::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
