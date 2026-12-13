use gguf_chunker::inference;
use std::path::Path;

#[test]
fn tiny_model_generates_deterministically() {
    let Ok(path) = std::env::var("GGUF_TEST_MODEL") else {
        return;
    };
    let first = inference::generate(Path::new(&path), "Once upon a time", 3, 42).unwrap();
    let second = inference::generate(Path::new(&path), "Once upon a time", 3, 42).unwrap();
    assert_eq!(first, second);
    assert!(!first.is_empty(), "expected at least one non-EOG token");
}

#[test]
fn callback_can_stop_generation() {
    use std::sync::atomic::AtomicBool;
    let Ok(path) = std::env::var("GGUF_TEST_MODEL") else {
        return;
    };
    let mut pieces = 0;
    let result = inference::generate_stream(
        Path::new(&path),
        "Once upon a time",
        inference::Options {
            max_tokens: 10,
            threads: 1,
            context_size: 128,
            ..Default::default()
        },
        &AtomicBool::new(false),
        |_| {
            pieces += 1;
            false
        },
    )
    .unwrap();
    assert_eq!(pieces, 1);
    assert!(!result.is_empty());
}
#[test]
fn pre_cancel_produces_nothing() {
    use std::sync::atomic::AtomicBool;
    let Ok(path) = std::env::var("GGUF_TEST_MODEL") else {
        return;
    };
    let result = inference::generate_stream(
        Path::new(&path),
        "Once upon a time",
        inference::Options::default(),
        &AtomicBool::new(true),
        |_| panic!("cancelled"),
    )
    .unwrap();
    assert!(result.is_empty());
}
