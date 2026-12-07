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

PROCESS_STARTED_AT = time.time()
PROCESS_CPU_STARTED = sum(os.times()[:2])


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


def cache_key(weights_sha256: str, body: dict, serving_fingerprint: str | None = None) -> str:
    """Key of a request in the response cache: the weights and what was asked.

    New measurements can bind the cache to the serving configuration by passing
    ``serving_fingerprint``. The default remains the historical D011 key so old
    evidence keeps its meaning.
    """
    asked = {
        "weights_sha256": weights_sha256,
        "messages": body["messages"],
        "max_tokens": body.get("max_tokens"),
        # 0 and 0.0 are one request: clients differ in how they write it.
        "temperature": float(body["temperature"]),
    }
    if serving_fingerprint is not None:
        asked["serving_fingerprint"] = serving_fingerprint
    return hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()


def canonical_sha256_json(value: dict) -> str:
    """Stable SHA-256 of a JSON object with no incidental whitespace."""

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def chained_log_row(sequence: int, previous: str, payload: dict) -> dict:
    row = {"sequence": sequence, "previous_sha256": previous, "payload": payload}
    row["row_sha256"] = canonical_sha256_json(row)
    return row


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
    parser.add_argument(
        "--launch-manifest",
        type=Path,
        help="write exact server launch/configuration provenance to this JSON file",
    )
    parser.add_argument(
        "--require-empty-cache",
        action="store_true",
        help="refuse to start when any cache file exists and is non-empty",
    )
    parser.add_argument(
        "--hash-chain-log",
        action="store_true",
        help="wrap server log rows in a sequence/previous-hash/row-hash chain",
    )
    parser.add_argument(
        "--bind-cache-to-serving-config",
        action="store_true",
        help="include the engine/context/thread/seed fingerprint in temperature-0 cache keys",
    )
    args = parser.parse_args()

    import llama_cpp  # imported late: optional dependency
    from llama_cpp import Llama

    models = {}
    digests = {}
    model_paths = {}
    for spec in args.model:
        model_id, path, digest = parse_model_spec(spec)
        actual = sha256_of(path)
        if actual != digest:
            raise SystemExit(f"{model_id}: sha256 {actual} is not the declared {digest}")
        digests[model_id] = digest
        model_paths[model_id] = str(path)
        models[model_id] = Llama(
            model_path=str(path),
            n_ctx=args.n_ctx,
            n_threads=args.threads,
            n_threads_batch=args.threads,
            verbose=False,
            seed=0,
        )
    if args.require_empty_cache:
        nonempty = [str(path) for path in args.cache if path.exists() and path.stat().st_size]
        if nonempty:
            raise SystemExit(f"cache files are not empty: {nonempty}")

    serving_config = {
        "engine": "llama-cpp-python",
        "engine_version": llama_cpp.__version__,
        "n_ctx": args.n_ctx,
        "n_threads": args.threads,
        "n_threads_batch": args.threads,
        "seed": 0,
    }
    serving_fingerprint = canonical_sha256_json(serving_config)
    cache_config_fingerprint = serving_fingerprint if args.bind_cache_to_serving_config else None

    log = args.log.open("a")
    log_sequence = 0
    log_previous = "GENESIS"
    cache: dict[str, dict] = {}
    for path in args.cache:
        cache.update(load_cache(path))
    cache_out = args.cache[0].open("a") if args.cache else None
    session = f"{time.strftime('%Y-%m-%dT%H%M%SZ', time.gmtime())}-pid{os.getpid()}"
    if args.launch_manifest:
        args.launch_manifest.write_text(
            json.dumps(
                {
                    "schema_version": "local-llm-launch-v1",
                    "session": session,
                    "pid": os.getpid(),
                    "argv": [str(part) for part in os.sys.argv],
                    "started_at": time.time(),
                    "process_started_at": PROCESS_STARTED_AT,
                    "model_load_wall_seconds": time.time() - PROCESS_STARTED_AT,
                    "model_load_cpu_seconds": sum(os.times()[:2]) - PROCESS_CPU_STARTED,
                    "port": args.port,
                    "threads": args.threads,
                    "n_ctx": args.n_ctx,
                    "cache_paths": [str(path) for path in args.cache],
                    "cache_enabled": bool(args.cache),
                    "cache_initially_empty": not any(
                        path.exists() and path.stat().st_size for path in args.cache
                    ),
                    "serving_config": serving_config,
                    "serving_fingerprint": serving_fingerprint,
                    "cache_bound_to_serving_config": bool(cache_config_fingerprint),
                    "hash_chain_log": bool(args.hash_chain_log),
                    "models": {
                        model_id: {"path": model_paths[model_id], "sha256": digest}
                        for model_id, digest in digests.items()
                    },
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )

    def cpu_seconds() -> float:
        return sum(os.times()[:2])

    def wire_response_bytes(payload: dict) -> bytes:
        """The exact serialized response body written to the socket."""

        return json.dumps(payload).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            pass

        def _send(self, status: int, payload: dict) -> None:
            out = wire_response_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_POST(self) -> None:  # noqa: N802 (http.server API)
            nonlocal log_sequence, log_previous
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
            key = (
                cache_key(digests[model_id], body, cache_config_fingerprint)
                if cacheable(body)
                else None
            )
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
                                "serving_fingerprint": cache_config_fingerprint,
                                "session": session,
                                "generated_at": time.time(),
                                "response": response,
                                "wire_response_sha256": hashlib.sha256(
                                    wire_response_bytes(response)
                                ).hexdigest(),
                                "wire_response_bytes": len(wire_response_bytes(response)),
                            }
                        )
                        + "\n"
                    )
                    cache_out.flush()
                    os.fsync(cache_out.fileno())
            raw_response = wire_response_bytes(response)
            response_wire_sha256 = hashlib.sha256(raw_response).hexdigest()
            response_wire_bytes_len = len(raw_response)
            payload = call_log_row(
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
            payload["wire_response_sha256"] = response_wire_sha256
            payload["wire_response_bytes"] = response_wire_bytes_len
            if args.hash_chain_log:
                payload = chained_log_row(log_sequence, log_previous, payload)
                log_sequence += 1
                log_previous = payload["row_sha256"]
            log.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            log.flush()
            self._send(200, response)

    print("ready", sorted(models), "session", session, "cached", len(cache), flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
