"""CI smoke test with a real small model, both JSON and SSE routes."""
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request

model, port = sys.argv[1], int(sys.argv[2])
base = f"http://127.0.0.1:{port}"
process = subprocess.Popen(
    ["cargo", "run", "--", "serve", model, "--port", str(port)],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError(f"server exited: {process.returncode}")
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=2) as response:
                data = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    else:
        raise RuntimeError("server did not become ready")
    name = data["data"][0]["id"]
    assert name == "test-model.gguf", data
    request = {"model": name, "messages": [{"role": "user", "content": "Once upon a time"}], "max_tokens": 3, "seed": 42}
    first_text = None
    for stream in (False, True):
        request["stream"] = stream
        payload = json.dumps(request).encode()
        with urllib.request.urlopen(urllib.request.Request(
            base + "/v1/chat/completions", payload,
            {"Content-Type": "application/json"}), timeout=120) as response:
            body = response.read().decode()
            assert response.status == 200
        if stream:
            assert "data: [DONE]" in body, body
            assert "chat.completion.chunk" in body, body
        else:
            result = json.loads(body)
            assert result["choices"][0]["message"]["role"] == "assistant", result
            first_text = result["choices"][0]["message"]["content"]
            assert first_text, result
    # A second generation reuses the loaded model, and produces identical seeded text.
    request["stream"] = False
    payload = json.dumps(request).encode()
    with urllib.request.urlopen(urllib.request.Request(
        base + "/v1/chat/completions", payload, {"Content-Type": "application/json"}), timeout=120) as response:
        assert json.load(response)["choices"][0]["message"]["content"] == first_text
    # Stopping at the first generated character must hide that character and everything after it.
    request["stop"] = first_text[0]
    payload = json.dumps(request).encode()
    with urllib.request.urlopen(urllib.request.Request(
        base + "/v1/chat/completions", payload, {"Content-Type": "application/json"}), timeout=120) as response:
        assert json.load(response)["choices"][0]["message"]["content"] == ""
    completion = {"model": name, "prompt": "Once upon a time", "max_tokens": 3,
                  "seed": 42, "temperature": 0.8, "top_p": 0.9}
    for stream in (False, True):
        completion["stream"] = stream
        with urllib.request.urlopen(urllib.request.Request(
            base + "/v1/completions", json.dumps(completion).encode(),
            {"Content-Type": "application/json"}), timeout=120) as response:
            body = response.read().decode()
        if stream:
            assert "data: [DONE]" in body and "text_completion" in body, body
        else:
            assert "text" in json.loads(body)["choices"][0], body
finally:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
