"""CUDA/vLLM OpenAI-compatible caller for the frozen corrected debate protocol.

Reuses the protocol definitions, prompts, validation rules, deterministic per-call seeding,
and cache format from ``experiments.agents.audited_debate`` without modifying that frozen file.
"""
from __future__ import annotations

import base64
import importlib.metadata
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path

from experiments.agents import audited_debate
from experiments.agents.audited_debate import (
    AGENTS,
    VERSION,
    atomic_json,
    digest,
    file_hash,
    readout,
    system_prompt,
    validate_output,
    visible_history,
)
from experiments.agents.llm_clients import _extract_json_object

__all__ = [
    "AGENTS",
    "VERSION",
    "AuditedVllmCaller",
    "atomic_json",
    "digest",
    "file_hash",
    "readout",
    "system_prompt",
    "validate_output",
    "visible_history",
]

_TRANSIENT_HTTP_CODES = {502, 503, 504}
_DEFAULT_IMAGE_CACHE_LIMIT = 512


def _safe_version(pkg: str) -> str:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _extract_choice_text(response_obj: dict) -> str:
    choices = response_obj.get("choices")
    if not choices or not isinstance(choices, list):
        raise ValueError(f"Malformed chat completion response (missing choices): {response_obj!r}")
    message = choices[0].get("message") or {}
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


class AuditedVllmCaller:
    """Thread-safe OpenAI-compatible vLLM caller matching AuditedCaller semantics."""

    def __init__(
        self,
        model_path: str | Path,
        out: str | Path,
        *,
        api_base: str = "http://127.0.0.1:8000/v1",
        served_model: str | None = None,
        dtype: str = "bfloat16",
        temperature: float = 0.7,
        max_tokens: int = 384,
        seed: int = 20260921,
        max_attempts: int = 3,
        request_timeout: float = 300.0,
        http_retries: int = 3,
        image_cache_limit: int = _DEFAULT_IMAGE_CACHE_LIMIT,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        model_dir = Path(model_path).expanduser().resolve()
        files = sorted(p for p in model_dir.iterdir() if p.is_file())
        if not any(p.suffix == ".safetensors" for p in files):
            raise FileNotFoundError(f"No .safetensors model weights found in {model_dir}")

        self.model_path = str(model_dir)
        self.out = Path(out)
        self.api_base = api_base.rstrip("/")
        self.served_model = served_model or model_dir.name
        self.dtype = dtype
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.max_attempts = max_attempts
        self.request_timeout = request_timeout
        self.http_retries = http_retries
        self.image_cache_limit = max(1, image_cache_limit)

        self.model_files = {p.name: file_hash(p) for p in files}
        self.runtime = {
            name: _safe_version(name) for name in ("torch", "vllm", "transformers", "numpy")
        }
        # Exclude api_base, GPU model, and absolute mount paths so caches survive VM restarts.
        self.identity = {
            "version": VERSION,
            "backend": "vllm-openai-chat",
            "dtype": self.dtype,
            "implementation_sha256": file_hash(Path(__file__)),
            "protocol_sha256": file_hash(Path(audited_debate.__file__)),
            "model_files": self.model_files,
            "runtime": self.runtime,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 1.0,
            "seed": seed,
            "max_attempts": max_attempts,
        }

        self._lock = threading.Lock()
        self.generated = 0
        self.cache_hits = 0
        self.elapsed = 0.0
        self._image_hashes: dict[str, str] = {}
        self._image_uris: OrderedDict[str, str] = OrderedDict()

    def _get_image_meta(self, image: Path) -> tuple[str, str]:
        """Return (sha256, data_uri) with a bounded LRU cache for base64 payloads."""
        key = str(image.resolve())
        with self._lock:
            sha = self._image_hashes.get(key)
            uri = self._image_uris.get(key)
            if sha is not None and uri is not None:
                self._image_uris.move_to_end(key)
                return sha, uri

        raw_bytes = image.read_bytes()
        sha = self._compute_sha256(raw_bytes)
        encoded = base64.b64encode(raw_bytes).decode("ascii")
        uri = f"data:image/png;base64,{encoded}"

        with self._lock:
            self._image_hashes[key] = sha
            self._image_uris[key] = uri
            self._image_uris.move_to_end(key)
            while len(self._image_uris) > self.image_cache_limit:
                self._image_uris.popitem(last=False)
        return sha, uri

    def _get_image_sha(self, image: Path) -> str:
        key = str(image.resolve())
        with self._lock:
            sha = self._image_hashes.get(key)
            if sha is not None:
                return sha
        sha = file_hash(image)
        with self._lock:
            self._image_hashes[key] = sha
        return sha

    @staticmethod
    def _compute_sha256(data: bytes) -> str:
        import hashlib

        return hashlib.sha256(data).hexdigest()

    def generate(self, system: str, user: str, image: Path, seed: int) -> tuple[str, float, dict]:
        _, data_uri = self._get_image_meta(image)
        payload = {
            "model": self.served_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": f"{system}\n\n{user}"},
                    ],
                }
            ],
            "temperature": self.temperature,
            "top_p": 1.0,
            "max_tokens": self.max_tokens,
            "seed": seed,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = f"{self.api_base}/chat/completions"
        headers = {"Content-Type": "application/json"}

        last_exc: Exception | None = None
        start = time.monotonic()
        for retry_idx in range(self.http_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                elapsed = time.monotonic() - start
                text = _extract_choice_text(resp_data)
                usage = resp_data.get("usage") or {}
                metadata: dict[str, int | float | str] = {}
                if isinstance(usage.get("prompt_tokens"), (int, float)):
                    metadata["prompt_tokens"] = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), (int, float)):
                    metadata["generation_tokens"] = usage["completion_tokens"]
                if isinstance(usage.get("total_tokens"), (int, float)):
                    metadata["total_tokens"] = usage["total_tokens"]
                return text, elapsed, metadata
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in _TRANSIENT_HTTP_CODES or retry_idx + 1 >= self.http_retries:
                    raise
            except urllib.error.URLError as exc:
                last_exc = exc
                if retry_idx + 1 >= self.http_retries:
                    raise
            time.sleep(min(2.0 ** retry_idx, 8.0))
        raise RuntimeError(f"Exhausted HTTP retries calling {url}: {last_exc!r}")

    def call(
        self,
        *,
        pid: str,
        config: str,
        agent: str,
        view: str,
        rnd: int,
        history: list[dict],
        image: Path,
    ) -> dict:
        image = Path(image)
        image_sha256 = self._get_image_sha(image)
        system = system_prompt(agent, view)
        errors: list[str] = []
        records: list[str] = []
        allowed = sorted({m["agent"] for m in history if m["agent"] != agent})

        for attempt in range(self.max_attempts):
            seed = int(digest([self.seed, pid, config, agent, rnd, attempt])[:8], 16)
            user = "\n".join(
                [
                    f"Agent identity (call metadata only): {agent}",
                    f"Round (call metadata only): {rnd}",
                    "Allowed names for depends_on_agents: " + json.dumps(allowed, ensure_ascii=False),
                    "Available completed prior-round reports: " + json.dumps(history, ensure_ascii=False),
                    "Validation feedback from the previous attempt: " + json.dumps(errors, ensure_ascii=False),
                    "Return the four-field output object now.",
                ]
            )
            key_input = {
                "identity": self.identity,
                "pid": pid,
                "config": config,
                "agent": agent,
                "round": rnd,
                "attempt": attempt,
                "generation_seed": seed,
                "system": system,
                "user": user,
                "image_sha256": image_sha256,
            }
            key = digest(key_input)
            path = self.out / "calls" / f"{key}.json"
            if path.exists() and json.loads(path.read_text()).get("infrastructure_error"):
                failed = self.out / "infrastructure_failures" / f"{key}-{time.time_ns()}.json"
                failed.parent.mkdir(parents=True, exist_ok=True)
                path.replace(failed)
            if path.exists():
                record = json.loads(path.read_text())
                with self._lock:
                    self.cache_hits += 1
                if record.get("input") != key_input:
                    raise RuntimeError("Cache identity mismatch")
                if record.get("infrastructure_error"):
                    raise RuntimeError(record["infrastructure_error"])
            else:
                record: dict = {
                    "input": key_input,
                    "image_path": f"{pid}/{image.name}",
                    "raw_text": None,
                }
                try:
                    raw, elapsed, tokens = self.generate(system, user, image, seed)
                except Exception as exc:
                    record["infrastructure_error"] = repr(exc)
                    atomic_json(path, record)
                    raise
                with self._lock:
                    self.generated += 1
                    self.elapsed += elapsed
                record.update(raw_text=raw, elapsed_s=elapsed, tokens=tokens)
                try:
                    parsed = _extract_json_object(raw)
                    json.dumps(parsed, allow_nan=False)
                except Exception as exc:
                    parsed = None
                    record["parse_error"] = repr(exc)
                record["parsed"] = parsed
                record["validation_errors"] = validate_output(parsed, agent, rnd)
                if isinstance(parsed, dict) and isinstance(parsed.get("depends_on_agents"), list):
                    visible = {m["agent"] for m in history if m["agent"] != agent}
                    if any(p not in visible for p in parsed["depends_on_agents"]):
                        record["validation_errors"].append(
                            "Attribution references an unavailable peer report."
                        )
                atomic_json(path, record)
            records.append(key)
            errors = record["validation_errors"]
            if not errors:
                return {
                    "agent": agent,
                    "round": rnd,
                    **record["parsed"],
                    "call_records": records,
                    "fallback": False,
                }
        return {
            "agent": agent,
            "round": rnd,
            "vote": "abstain",
            "p_hotspot": 0.5,
            "rationale": f"No valid response after {self.max_attempts} recorded attempts.",
            "depends_on_agents": [],
            "call_records": records,
            "fallback": True,
        }
