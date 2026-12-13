//! Normal llama.cpp CPU mmap loader. Native errors become Rust errors, never panics.
use std::{
    ffi::{CStr, CString},
    os::raw::{c_char, c_int},
    path::Path,
};

unsafe extern "C" {
    fn gguf_generate(
        path: *const c_char,
        prompt: *const c_char,
        max_tokens: u32,
        seed: u32,
        output: *mut c_char,
        capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
}

pub fn generate(path: &Path, prompt: &str, max_tokens: u32, seed: u32) -> Result<String, String> {
    if !(1..=4096).contains(&max_tokens) {
        return Err("max_tokens must be between 1 and 4096".into());
    }
    let path =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "model path contains NUL")?;
    let prompt = CString::new(prompt).map_err(|_| "prompt contains NUL")?;
    let mut output = vec![0u8; max_tokens as usize * 1024 + 1];
    let mut error = vec![0u8; 512];
    // SAFETY: both input pointers are NUL-terminated; output/error are writable, correctly
    // sized, and the C++ bridge catches exceptions before crossing this FFI boundary.
    let result = unsafe {
        gguf_generate(
            path.as_ptr(),
            prompt.as_ptr(),
            max_tokens,
            seed,
            output.as_mut_ptr().cast(),
            output.len(),
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if result != 0 {
        // SAFETY: bridge always NUL-terminates its caller-owned error buffer on failure.
        let message = unsafe { CStr::from_ptr(error.as_ptr().cast()) }.to_string_lossy();
        return Err(message.into_owned());
    }
    // Token pieces are UTF-8 fragments; concatenate all bytes before decoding.
    let end = output
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(output.len());
    String::from_utf8(output[..end].to_vec()).map_err(|error| error.to_string())
}

/// Inference configuration for the normal CPU mmap loader.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_tokens: u32,
    pub seed: u32,
    /// Zero selects llama.cpp's default thread count.
    pub threads: u32,
    /// Zero sizes the context to this prompt plus the generated tokens.
    pub context_size: u32,
    pub mlock: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            max_tokens: 32,
            seed: 42,
            threads: 0,
            context_size: 0,
            mlock: false,
        }
    }
}

unsafe extern "C" {
    fn gguf_generate_ex(
        path: *const c_char,
        prompt: *const c_char,
        max_tokens: u32,
        seed: u32,
        threads: u32,
        context_size: u32,
        mlock: bool,
        callback: unsafe extern "C" fn(*const c_char, usize, *mut std::ffi::c_void) -> c_int,
        user: *mut std::ffi::c_void,
        output: *mut c_char,
        capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
}

struct CallbackState<'a> {
    on_piece: &'a mut dyn FnMut(&[u8]) -> bool,
    cancel: &'a std::sync::atomic::AtomicBool,
}
unsafe extern "C" fn trampoline(
    data: *const c_char,
    length: usize,
    user: *mut std::ffi::c_void,
) -> c_int {
    // SAFETY: user points to a live CallbackState for the duration of this synchronous FFI call.
    let state = unsafe { &mut *user.cast::<CallbackState<'_>>() };
    if state.cancel.load(std::sync::atomic::Ordering::Relaxed) {
        return 0;
    }
    if data.is_null() {
        return 1;
    }
    // SAFETY: the native bridge owns the piece buffer and keeps it alive during this callback.
    let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), length) };
    i32::from((state.on_piece)(bytes))
}

/// Emits raw token piece bytes synchronously. A callback returning false or a set cancel flag
/// stops generation at the next token boundary. UTF-8 code points may cross piece boundaries.
pub fn generate_stream(
    path: &Path,
    prompt: &str,
    options: Options,
    cancel: &std::sync::atomic::AtomicBool,
    mut on_piece: impl FnMut(&[u8]) -> bool,
) -> Result<String, String> {
    if !(1..=4096).contains(&options.max_tokens)
        || options.threads > 1024
        || options.context_size > 32768
    {
        return Err("invalid max_tokens, threads or context_size".into());
    }
    let path =
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| "model path contains NUL")?;
    let prompt = CString::new(prompt).map_err(|_| "prompt contains NUL")?;
    let mut output = vec![0u8; options.max_tokens as usize * 1024 + 1];
    let mut error = vec![0u8; 512];
    let mut state = CallbackState {
        on_piece: &mut on_piece,
        cancel,
    };
    // SAFETY: C strings and output buffers remain alive for the duration of the call; the
    // callback state stays valid, and the bridge catches native exceptions at its boundary.
    let result = unsafe {
        gguf_generate_ex(
            path.as_ptr(),
            prompt.as_ptr(),
            options.max_tokens,
            options.seed,
            options.threads,
            options.context_size,
            options.mlock,
            trampoline,
            (&mut state as *mut CallbackState<'_>).cast(),
            output.as_mut_ptr().cast(),
            output.len(),
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if result != 0 {
        // SAFETY: the bridge writes a NUL-terminated error message for nonzero returns.
        return Err(unsafe { CStr::from_ptr(error.as_ptr().cast()) }
            .to_string_lossy()
            .into_owned());
    }
    let end = output
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(output.len());
    String::from_utf8(output[..end].to_vec()).map_err(|error| error.to_string())
}
