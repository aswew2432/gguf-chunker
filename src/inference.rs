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
