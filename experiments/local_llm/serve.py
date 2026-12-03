"""OpenAI-compatible endpoint over llama.cpp for local open-weight arms.

Serves one or more GGUF files on 127.0.0.1 so `scripts.full_run --base-url`
can score real language models on a CPU with no key and no spend
(docs/DECISIONS.md D009). It is deliberately small:

- one request at a time, routed by the request's `model` field;
- the weights' sha256 is checked against the value given on the command line
  before the port opens, so a run cannot be served by a different file;
- no server-side prompt, grammar or sampling override: the request's
  messages, `temperature` and `max_tokens` are passed through unchanged;
- one JSON line per call (wall, CPU seconds, token usage, load average,
  thread count) is
  appended to `--log`, which is the effort record for the run;
- with `--cache FILE` (docs/DECISIONS.md D011) every response generated at
  temperature 0 is appended to FILE under a key made of the weights' sha256
  and the request, and an identical later request is answered from the file.
  That is the checkpoint of a long run: stop the server, start it again
  with the same file, and send the same requests. A cached answer is logged
  with `"cache": "hit"` and costs no model call; only temperature-0 requests
  are cached. A temperature-0 response is not guaranteed to come back the
  same on a second generation (docs/DECISIONS.md D013), so the first
  response stored is the record.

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


def cache_key(weights_sha256: str, body: dict) -> str:
    """Key of a request in the response cache: the weights and what was asked."""
    asked = {
        "weights_sha256": weights_sha256,
        "messages": body["messages"],
        "max_tokens": body.get("max_tokens"),
        # 0 and 0.0 are one request: clients differ in how they write it.
        "temperature": float(body["temperature"]),
    }
    return hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()


def cacheable(body: dict) -> bool:
    """Only temperature 0 is cached. The first response is the record (D013)."""
    return body.get("temperature") == 0


def call_log_row(
    *,
    model_id: str,
    session: str,
    hit: bool,
    key: str | None,
    wall_s: float,
    cpu_s: float,
    usage: dict,
    body: dict,
    threads: int,
) -> dict:
    """One line of the effort log. `threads` is the server's thread count:
    sessions of one run may differ in it (docs/DECISIONS.md D014)."""
    return {
        "model": model_id,
        "session": session,
        "at": round(time.time(), 3),
        "cache": "hit" if hit else ("miss" if key is not None else "off"),
        "key": key,
        "wall_s": round(wall_s, 4),
        "cpu_s": round(cpu_s, 4),
        "usage": usage,
        "temperature": body.get("temperature"),
        "max_tokens": body.get("max_tokens"),
        "loadavg_1m": os.getloadavg()[0],
        "threads": threads,
    }


def load_cache(path: Path) -> dict[str, dict]:
    """key -> stored response. A torn last line (killed mid-write) is dropped."""
    cache: dict[str, dict] = {}
    if not path.exists():
        return cache
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "key" in row and "response" in row:
            cache[row["key"]] = row["response"]
    return cache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-ctx", type=int, default=2048)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument(
        "--cache",
        type=Path,
        action="append",
        default=[],
        help="response cache (JSONL); repeatable. All are read, the first is appended to",
    )
    args = parser.parse_args()

    from llama_cpp import Llama  # imported late: optional dependency

    models = {}
    digests = {}
    for spec in args.model:
        model_id, path, digest = parse_model_spec(spec)
        actual = sha256_of(path)
        if actual != digest:
            raise SystemExit(f"{model_id}: sha256 {actual} is not the declared {digest}")
        digests[model_id] = digest
        models[model_id] = Llama(
            model_path=str(path),
            n_ctx=args.n_ctx,
            n_threads=args.threads,
            n_threads_batch=args.threads,
            verbose=False,
            seed=0,
        )
    log = args.log.open("a")
    cache: dict[str, dict] = {}
    for path in args.cache:
        cache.update(load_cache(path))
    cache_out = args.cache[0].open("a") if args.cache else None
    session = f"{time.strftime('%Y-%m-%dT%H%M%SZ', time.gmtime())}-pid{os.getpid()}"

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
            key = cache_key(digests[model_id], body) if cacheable(body) else None
            wall, cpu = time.perf_counter(), cpu_seconds()
            hit = key is not None and key in cache
            if hit:
                response = cache[key]
            else:
                response = llm.create_chat_completion(**kwargs)
                response["model"] = model_id
                if key is not None and cache_out is not None:
                    cache[key] = response
                    cache_out.write(
                        json.dumps(
                            {
                                "key": key,
                                "model": model_id,
                                "weights_sha256": digests[model_id],
                                "session": session,
                                "generated_at": time.time(),
                                "response": response,
                            }
                        )
                        + "\n"
                    )
                    cache_out.flush()
                    os.fsync(cache_out.fileno())
            log.write(
                json.dumps(
                    call_log_row(
                        model_id=model_id,
                        session=session,
                        hit=hit,
                        key=key,
                        wall_s=time.perf_counter() - wall,
                        cpu_s=cpu_seconds() - cpu,
                        usage=response["usage"],
                        body=body,
                        threads=args.threads,
                    )
                )
                + "\n"
            )
            log.flush()
            self._send(200, response)

    print("ready", sorted(models), "session", session, "cached", len(cache), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
