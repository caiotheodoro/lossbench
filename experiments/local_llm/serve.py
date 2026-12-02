"""OpenAI-compatible endpoint over llama.cpp for local open-weight arms.

Serves one or more GGUF files on 127.0.0.1 so `scripts.full_run --base-url`
can score real language models on a CPU with no key and no spend
(docs/DECISIONS.md D009). It is deliberately small:

- one request at a time, routed by the request's `model` field;
- the weights' sha256 is checked against the value given on the command line
  before the port opens, so a run cannot be served by a different file;
- no server-side prompt, grammar or sampling override: the request's
  messages, `temperature` and `max_tokens` are passed through unchanged;
- one JSON line per call (wall, CPU seconds, token usage, load average) is
  appended to `--log`, which is the effort record for the run.

Not a dependency of the package: needs `llama-cpp-python` (0.3.38 was used)
in whatever interpreter runs this file.

    python experiments/local_llm/serve.py --port 18741 --threads 6 \
        --log /tmp/calls.jsonl \
        --model qwen2.5-1.5b-instruct-q4_k_m=/models/q15.gguf@<sha256> \
        --model qwen2.5-3b-instruct-q4_k_m=/models/q3.gguf@<sha256>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_model_spec(spec: str) -> tuple[str, Path, str]:
    """`id=path@sha256` -> (id, path, sha256). The hash is mandatory."""
    model_id, _, rest = spec.partition("=")
    path, _, digest = rest.rpartition("@")
    if not model_id or not path or len(digest) != 64:
        raise ValueError(f"--model must be id=path@sha256 (64 hex), got {spec!r}")
    return model_id, Path(path), digest.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    args = parser.parse_args()

    from llama_cpp import Llama  # imported late: optional dependency

    models = {}
    for spec in args.model:
        model_id, path, digest = parse_model_spec(spec)
        actual = sha256_of(path)
        if actual != digest:
            raise SystemExit(f"{model_id}: sha256 {actual} is not the declared {digest}")
        models[model_id] = Llama(
            model_path=str(path),
            n_ctx=args.n_ctx,
            n_threads=args.threads,
            n_threads_batch=args.threads,
            verbose=False,
            seed=0,
        )
    log = args.log.open("a")

    def cpu_seconds() -> float:
        return sum(os.times()[:2])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

        def _send(self, status: int, payload: dict) -> None:
            out = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            model_id = body.get("model")
            llm = models.get(model_id)
            if llm is None:
                self._send(404, {"error": {"message": f"unknown model {model_id!r}"}})
                return
            kwargs = {"messages": body["messages"]}
            for key in ("max_tokens", "temperature"):
                if key in body:
                    kwargs[key] = body[key]
            wall, cpu = time.perf_counter(), cpu_seconds()
            response = llm.create_chat_completion(**kwargs)
            response["model"] = model_id
            log.write(
                json.dumps(
                    {
                        "model": model_id,
                        "wall_s": round(time.perf_counter() - wall, 4),
                        "cpu_s": round(cpu_seconds() - cpu, 4),
                        "usage": response["usage"],
                        "temperature": body.get("temperature"),
                        "max_tokens": body.get("max_tokens"),
                        "loadavg_1m": os.getloadavg()[0],
                    }
                )
                + "\n"
            )
            log.flush()
            self._send(200, response)

    print("ready", sorted(models), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
