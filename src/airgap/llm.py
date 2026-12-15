"""Run a GGUF model with llama.cpp's llama-server on localhost and talk to its OpenAI-style API.
Only the standard library is used, so the client works inside a minimal offline container."""
import json
import os
import subprocess
import time
import urllib.request

LLAMA_DIR = os.environ.get("LLAMA_DIR", "models/llama.cpp/llama-b13304")


class LlamaServer:
    def __init__(self, model_path, port=8088, ctx=4096, threads=None, log="outputs/llama-server.log", jinja=False):
        self.url = f"http://127.0.0.1:{port}"
        exe = os.path.join(LLAMA_DIR, "llama-server")
        cmd = [exe, "-m", model_path, "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
               "-t", str(threads or os.cpu_count()), "--no-webui"]
        if jinja:   # use the model's own chat template, needed for native tool calls
            cmd.append("--jinja")
        env = dict(os.environ, LD_LIBRARY_PATH=LLAMA_DIR)
        os.makedirs(os.path.dirname(log), exist_ok=True)
        self.proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
        for _ in range(600):
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited, see {log}")
            try:
                if json.load(urllib.request.urlopen(self.url + "/health", timeout=2)).get("status") == "ok":
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server did not become ready")

    def complete(self, messages, tools=None, tool_choice=None, max_tokens=256, temperature=0.0):
        """Raw call: returns (message dict, timings). The message may hold tool_calls."""
        body = dict(messages=messages, max_tokens=max_tokens, temperature=temperature, seed=0)
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(req, timeout=1800))
        return r["choices"][0]["message"], r.get("timings", {})

    def chat(self, messages, max_tokens=256, temperature=0.0):
        msg, timings = self.complete(messages, max_tokens=max_tokens, temperature=temperature)
        return msg.get("content") or "", timings

    def close(self):
        self.proc.terminate()
        self.proc.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
