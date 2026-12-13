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

#[repr(C)]
struct NativeMessage {
    role: *const c_char,
    content: *const c_char,
}
unsafe extern "C" {
    fn gguf_model_open(
        path: *const c_char,
        mlock: bool,
        error: *mut c_char,
        capacity: usize,
    ) -> *mut std::ffi::c_void;
    fn gguf_model_close(model: *mut std::ffi::c_void);
    fn gguf_model_chat_template(
        model: *mut std::ffi::c_void,
        messages: *const NativeMessage,
        count: usize,
        output: *mut c_char,
        capacity: usize,
    ) -> c_int;
    fn gguf_model_generate(
        model: *mut std::ffi::c_void,
        prompt: *const c_char,
        max_tokens: u32,
        seed: u32,
        threads: u32,
        context_size: u32,
        temperature: f32,
        top_p: f32,
        callback: unsafe extern "C" fn(*const c_char, usize, *mut std::ffi::c_void) -> c_int,
        user: *mut std::ffi::c_void,
        output: *mut c_char,
        capacity: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
}

/// Owns one native model. Access from multiple threads must be serialized by a Mutex.
pub struct LoadedModel(*mut std::ffi::c_void);
// SAFETY: ownership is moved between threads, never accessed concurrently; server wraps it in Mutex.
unsafe impl Send for LoadedModel {}
impl Drop for LoadedModel {
    fn drop(&mut self) {
        // SAFETY: this pointer was returned by gguf_model_open and is freed exactly once.
        unsafe { gguf_model_close(self.0) }
    }
}
impl LoadedModel {
    pub fn open(path: &Path) -> Result<Self, String> {
        let path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "model path contains NUL")?;
        let mut error = vec![0u8; 512];
        // SAFETY: path and writable error buffer live across this call.
        let model = unsafe {
            gguf_model_open(path.as_ptr(), false, error.as_mut_ptr().cast(), error.len())
        };
        if model.is_null() {
            // SAFETY: native function writes a terminated error message when open fails.
            return Err(unsafe { CStr::from_ptr(error.as_ptr().cast()) }
                .to_string_lossy()
                .into_owned());
        }
        Ok(Self(model))
    }

    /// Returns None only if GGUF has no template. Unsupported templates return an error.
    pub fn format_chat(&mut self, messages: &[(&str, &str)]) -> Result<Option<String>, String> {
        let roles: Vec<CString> = messages
            .iter()
            .map(|(role, _)| CString::new(*role).map_err(|_| "role contains NUL".to_owned()))
            .collect::<Result<_, _>>()?;
        let contents: Vec<CString> = messages
            .iter()
            .map(|(_, text)| CString::new(*text).map_err(|_| "content contains NUL".to_owned()))
            .collect::<Result<_, _>>()?;
        let native: Vec<NativeMessage> = roles
            .iter()
            .zip(&contents)
            .map(|(role, content)| NativeMessage {
                role: role.as_ptr(),
                content: content.as_ptr(),
            })
            .collect();
        let mut output = vec![0u8; 1024];
        loop {
            // SAFETY: all message strings and the output buffer live across this call.
            let length = unsafe {
                gguf_model_chat_template(
                    self.0,
                    native.as_ptr(),
                    native.len(),
                    output.as_mut_ptr().cast(),
                    output.len(),
                )
            };
            match length {
                -1 => return Ok(None),
                n if n < 0 => {
                    return Err(
                        "model chat template is not supported by this llama.cpp release".into(),
                    )
                }
                n if n as usize > 1024 * 1024 => return Err("chat prompt exceeds 1 MB".into()),
                n if n as usize >= output.len() => output.resize(n as usize + 1, 0),
                n => {
                    return String::from_utf8(output[..n as usize].to_vec())
                        .map(Some)
                        .map_err(|e| e.to_string())
                }
            }
        }
    }

    pub fn generate_stream(
        &mut self,
        prompt: &str,
        options: Options,
        temperature: f32,
        top_p: f32,
        cancel: &std::sync::atomic::AtomicBool,
        mut on_piece: impl FnMut(&[u8]) -> bool,
    ) -> Result<String, String> {
        if !(1..=4096).contains(&options.max_tokens)
            || options.threads > 1024
            || options.context_size > 32768
            || !temperature.is_finite()
            || temperature < 0.0
            || temperature > 10.0
            || !top_p.is_finite()
            || !(0.0..=1.0).contains(&top_p)
            || top_p == 0.0
        {
            return Err("invalid generation settings".into());
        }
        let prompt = CString::new(prompt).map_err(|_| "prompt contains NUL")?;
        let mut output = vec![0u8; options.max_tokens as usize * 1024 + 1];
        let mut error = vec![0u8; 512];
        let mut state = CallbackState {
            on_piece: &mut on_piece,
            cancel,
        };
        // SAFETY: model is owned by self; synchronous native call owns neither input nor output
        // memory, and the callback state is valid for the duration of this call.
        let result = unsafe {
            gguf_model_generate(
                self.0,
                prompt.as_ptr(),
                options.max_tokens,
                options.seed,
                options.threads,
                options.context_size,
                temperature,
                top_p,
                trampoline,
                (&mut state as *mut CallbackState<'_>).cast(),
                output.as_mut_ptr().cast(),
                output.len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if result != 0 {
            // SAFETY: native function NUL-terminates errors on nonzero returns.
            return Err(unsafe { CStr::from_ptr(error.as_ptr().cast()) }
                .to_string_lossy()
                .into_owned());
        }
        let end = output
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(output.len());
        String::from_utf8(output[..end].to_vec()).map_err(|e| e.to_string())
    }
}
