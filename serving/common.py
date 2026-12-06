"""Shared SGLang runtime setup: image, model cache, server launch and readiness."""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import modal

SGLANG_IMAGE = "lmsysorg/sglang:v0.5.23-cu130-runtime"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LABEL_TOKEN_IDS = (9454, 2753)  # "Yes", "No" for this tokenizer
CACHE_ROOT = "/model-cache"
PORT = 30000
BASE_URL = f"http://127.0.0.1:{PORT}"

image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({"HF_HUB_CACHE": f"{CACHE_ROOT}/hub", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("serving")
)
cache = modal.Volume.from_name("llm-serving-model-cache", create_if_missing=True)
auth = modal.Secret.from_local_environ(["SGLANG_API_KEY"])

GPU_FUNCTION = dict(
    image=image, gpu="L4", cpu=2, memory=8192,
    volumes={CACHE_ROOT: cache}, secrets=[auth],
    timeout=600, startup_timeout=600,
)


def server_command(model_path: str, api_key: str) -> list[str]:
    return [
        sys.executable, "-u", "-m", "sglang.launch_server",
        "--model-path", model_path,
        "--served-model-name", MODEL_ID,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--dtype", "float16", "--context-length", "2048",
        "--max-running-requests", "8", "--cuda-graph-max-bs-decode", "8",
        "--mem-fraction-static", "0.5", "--enable-metrics",
        "--api-key", api_key,
    ]


def prepare_model() -> str:
    """Download (or reuse) the pinned model and verify the scoring label tokens."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    model_path = snapshot_download(
        MODEL_ID, revision=MODEL_REVISION, cache_dir=f"{CACHE_ROOT}/hub",
        ignore_patterns=["*.bin", "*.h5", "*.msgpack"],
    )
    if Path(model_path).name != MODEL_REVISION:
        raise RuntimeError("Model did not resolve to the pinned revision")
    cache.commit()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    ids = tuple(tokenizer.encode(label, add_special_tokens=False) for label in ("Yes", "No"))
    if tuple(i[0] for i in ids) != LABEL_TOKEN_IDS or any(len(i) != 1 for i in ids):
        raise RuntimeError(f"Unexpected label token ids: {ids}")
    return model_path


def wait_ready(process, headers: dict, timeout_s: float = 300) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"SGLang exited during startup with code {process.returncode}")
        try:
            with urlopen(Request(BASE_URL + "/health", headers=headers), timeout=2) as r:
                if r.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(f"SGLang not ready after {timeout_s}s")


def stop_server(process) -> None:
    """Stop the whole process group, including model-worker children."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def check_scoring(api_key: str) -> None:
    """Send one known search to the local server and validate the response shape."""
    payload = {
        "model": MODEL_ID,
        "query": 'Does this job match a search for "Backend engineering jobs using Java in Seattle"? '
                 "Answer Yes or No.\nJob description:\n",
        "items": [
            "Java backend engineer building distributed systems in Seattle\nAnswer:",
            "Frontend developer building React interfaces in Seattle\nAnswer:",
            "Restaurant chef preparing meals in Seattle\nAnswer:",
        ],
        "label_token_ids": list(LABEL_TOKEN_IDS),
        "apply_softmax": True,
        "item_first": False,
    }
    request = Request(
        BASE_URL + "/v1/score", data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urlopen(request, timeout=30) as response:
        rows = json.load(response).get("scores")
    if not isinstance(rows, list) or len(rows) != 3:
        raise RuntimeError("Startup check: wrong number of score rows")
    for row in rows:
        if len(row) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in row) \
                or abs(sum(row) - 1) > 1e-3:
            raise RuntimeError("Startup check: invalid probabilities")


def start_sglang() -> None:
    """Start SGLang on PORT, wait for health, verify scoring, then return.

    Used as the body of a modal.web_server function: the server keeps running after return.
    """
    api_key = os.environ["SGLANG_API_KEY"]
    model_path = prepare_model()
    process = subprocess.Popen(
        server_command(model_path, api_key), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True, text=True, bufsize=1,
    )

    def stream_logs():  # forward logs with the API key redacted
        for line in process.stdout:
            print("[sglang] " + line.replace(api_key, "[redacted]"), end="", flush=True)

    threading.Thread(target=stream_logs, daemon=True).start()
    try:
        wait_ready(process, headers={"Authorization": f"Bearer {api_key}"})
        check_scoring(api_key)
    except Exception:
        stop_server(process)
        raise
    print(f"READY: {MODEL_ID}@{MODEL_REVISION[:8]}", flush=True)
