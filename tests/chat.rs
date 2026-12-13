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
