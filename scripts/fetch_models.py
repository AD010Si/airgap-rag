"""Download the pinned llama.cpp CPU build and the GGUF models, resuming broken downloads and
checking each model's SHA-256 against the one Hugging Face publishes. Run once, online;
everything after this works offline.

    python scripts/fetch_models.py               # all models
    python scripts/fetch_models.py qwen2.5-1.5b  # one
"""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import urllib.request

LLAMA_BUILD = "b13304"
MODELS = {
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
    "qwen3-4b": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
}
UA = {"User-Agent": "Mozilla/5.0"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def expected(repo, name):
    url = f"https://huggingface.co/api/models/{repo}/tree/main"
    for f in json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA))):
        if f["path"] == name:
            return f["size"], f["lfs"]["oid"]
    raise KeyError(name)


def fetch_model(key):
    repo, name = MODELS[key]
    size, digest = expected(repo, name)
    path = os.path.join("models", name)
    for _ in range(10):
        if os.path.exists(path) and os.path.getsize(path) >= size:
            break
        subprocess.run(["curl", "-sL", "-A", UA["User-Agent"], "-C", "-", "-o", path,
                        f"https://huggingface.co/{repo}/resolve/main/{name}"])
    if os.path.getsize(path) != size or sha256(path) != digest:
        os.remove(path)
        sys.exit(f"FAILED {name}: size or sha256 mismatch, deleted")
    print(f"ok {name} {size / 1e9:.2f} GB sha256 {digest[:12]}…")


def fetch_llama():
    d = os.path.join("models", "llama.cpp")
    if os.path.exists(os.path.join(d, f"llama-{LLAMA_BUILD}", "llama-server")):
        return
    os.makedirs(d, exist_ok=True)
    tgz = os.path.join(d, "llama.tar.gz")
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}/llama-{LLAMA_BUILD}-bin-ubuntu-x64.tar.gz"
    subprocess.run(["curl", "-sL", "-A", UA["User-Agent"], "-o", tgz, url], check=True)
    with tarfile.open(tgz) as t:
        t.extractall(d, filter="data")
    os.remove(tgz)
    print(f"ok llama.cpp {LLAMA_BUILD}")


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    fetch_llama()
    for k in sys.argv[1:] or MODELS:
        fetch_model(k)
