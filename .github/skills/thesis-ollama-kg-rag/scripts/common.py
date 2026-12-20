"""Shared helpers: config, I/O, tokenizer budgets and the Ollama client used by every stage."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
import threading
import uuid
import zipfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPTS_DIR.parent


# ---------------------------------------------------------------- config / io
def load_config() -> dict:
    env = os.environ.get("THESIS_CONFIG")
    local = Path("thesis_config.yaml")
    path = Path(env) if env else (local if local.exists() else SKILL_DIR / "assets" / "config.yaml")
    cfg = yaml.safe_load(path.read_text())
    cfg["_config_path"] = str(path.resolve())
    cfg["_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    set_seed(cfg["seed"])
    return cfg


def work(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["paths"]["work_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    with Path(path).open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows) -> None:
    with Path(path).open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stable_int(*parts) -> int:
    """Deterministic per-item seed (Python's hash() is salted per process)."""
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class RawEvidence:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.cache: dict[str, tuple[dict, str, str]] = {}

    def check(self, passage: dict, quote: str) -> dict:
        if passage.get("release") != self.cfg["corpus"]["release"] or passage.get("spec") not in self.cfg["corpus"]["specs"]:
            raise ValueError("Evidence is outside the configured release/specification scope")
        source = passage["source"]
        if source not in self.cache:
            root = Path(self.cfg["paths"]["tspec_dir"])
            relative = Path(source)
            expected = Path(f"Rel-{self.cfg['corpus']['release']}") / f"{passage['spec'].split('.')[0]}_series"
            if relative.parent != expected or relative.name.split("-")[0] != passage["spec"].replace(".", ""):
                raise ValueError(f"Unexpected raw source path: {source}")
            md_path = root / relative
            docx_path = md_path.with_suffix(".docx")
            md_raw, docx_raw = md_path.read_bytes(), docx_path.read_bytes()
            if any(raw.startswith(b"version https://git-lfs.github.com/spec/v1") for raw in (md_raw, docx_raw)):
                raise ValueError(f"Raw source download incomplete: {source}")
            with zipfile.ZipFile(docx_path) as archive:
                document = ET.fromstring(archive.read("word/document.xml"))
            namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            docx_text = "\n".join("".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
                                  for paragraph in document.findall(".//w:p", namespace))
            citation = {"release": passage["release"], "spec": passage["spec"], "version": passage["version"],
                        "folder": str(md_path.parent), "md_name": md_path.name, "md_path": str(md_path),
                        "docx_name": docx_path.name, "docx_path": str(docx_path),
                        "md_sha256": hashlib.sha256(md_raw).hexdigest(),
                        "docx_sha256": hashlib.sha256(docx_raw).hexdigest()}
            self.cache[source] = citation, md_raw.decode("utf-8"), docx_text
        citation, md_text, docx_text = self.cache[source]
        md_ok = quote_in_text(quote, md_text)
        docx_ok = quote_in_text(quote, docx_text)
        return citation | {"passage_id": passage["id"], "clause": passage["clause"], "quote": quote,
                           "raw_md_ok": md_ok, "raw_docx_ok": docx_ok,
                           "source_validated": md_ok and docx_ok}


def load_split(cfg: dict, split: str) -> list[str]:
    return [line.strip() for line in work(cfg, "split", f"{split}_ids.txt").read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- tokens
@lru_cache(maxsize=4)
def _tokenizer(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def tokenizer(cfg: dict):
    return _tokenizer(cfg["models"]["generator_hf_tokenizer"])


@lru_cache(maxsize=512)
def _token_count(name: str, text: str) -> int:
    return len(_tokenizer(name).encode(text, add_special_tokens=False))


def ntok(cfg: dict, text: str) -> int:
    if not text:
        return 0
    if len(text) > 4096:
        return len(tokenizer(cfg).encode(text, add_special_tokens=False))
    return _token_count(cfg["models"]["generator_hf_tokenizer"], text)


_SENT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z0-9(\-\"'\[])|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def trim_to_tokens(cfg: dict, text: str, budget: int) -> str:
    """Longest sentence-boundary prefix of `text` within `budget` tokens ('' if none fits)."""
    if budget <= 0:
        return ""
    if ntok(cfg, text) <= budget:
        return text
    kept: list[str] = []
    for s in split_sentences(text):
        if ntok(cfg, " ".join(kept + [s])) > budget:
            break
        kept.append(s)
    return " ".join(kept)


# ---------------------------------------------------------------- ollama
_CLIENT = None


def ollama_client(cfg: dict):
    global _CLIENT
    if _CLIENT is None:
        import ollama
        _CLIENT = ollama.Client(host=cfg["ollama"]["host"], timeout=cfg["ollama"]["timeout_s"])
    return _CLIENT


def parse_json(text: str):
    """Parse JSON with multiple fallback strategies for malformed LLM output.
    
    Returns:
        A dict if valid JSON object found, None otherwise.
        Never returns a string, even if a string is valid JSON.
    """
    if not text:
        return None
        
    try:
        result = json.loads(text)
        # Only return dicts, not strings or other JSON types
        if isinstance(result, dict):
            return result
    except (json.JSONDecodeError, TypeError):
        pass
    
    # Attempt to extract outermost { ... }
    m = re.search(r"\{.*\}", text or "", re.S)
    if m:
        try:
            result = json.loads(m.group(0))
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass
    
    # Handle trailing unclosed JSON caused by token budget cuts
    s = (text or "").strip()
    if s.startswith("{"):
        # Close trailing incomplete object or array
        for suffix in ("}", "]}", '"]}', '"}]}', '}]}', '"}]}}', '"}}', '}}}'):
            try:
                result = json.loads(s + suffix)
                if isinstance(result, dict):
                    return result
            except json.JSONDecodeError:
                pass
    
    # Try to recover from Ollama schema format mode issues
    # Sometimes Ollama produces lines like: \n  "key": "value"
    # Try to build a minimal object
    if '"' in text and ':' in text:
        # Extract all key-value pairs
        pairs = re.findall(r'"([^"]+)"\s*:\s*([^,}]*?)(?=[,}]|\n|$)', text)
        if pairs:
            try:
                obj = {}
                for key, val in pairs:
                    val = val.strip().strip('"\'')
                    obj[key] = val
                if obj:  # Only return if we found at least one pair
                    return obj
            except:
                pass
    
    return None


def llm(cfg: dict, role: str, messages: list[dict], schema: dict | None = None,
        seed: int | None = None, max_tokens: int | None = None) -> dict:
    """One chat call with temperature 0, fixed seed, explicit num_ctx and retries.

    Raises after `max_retries` so callers can log an execution error (never a silent exclusion).
    """
    o = cfg["ollama"]
    model = cfg["models"][role]
    if str(model).startswith("openai:"):
        return _llm_openai(cfg, role, model[len("openai:"):], messages, schema, seed, max_tokens)
    options = {"temperature": 0, "seed": cfg["seed"] if seed is None else seed, "num_ctx": o["num_ctx"]}
    if max_tokens:
        options["num_predict"] = max_tokens
    last_err = None
    for attempt in range(o.get("max_retries", 3)):
        try:
            t0 = time.perf_counter()
            r = ollama_client(cfg).chat(model=model, messages=messages, format=schema,
                                        options=options, keep_alive=o["keep_alive"])
            wall = time.perf_counter() - t0
            content = r.message.content or ""
            in_est = sum(ntok(cfg, m["content"]) for m in messages)
            return {
                "content": content,
                "json": parse_json(content) if schema is not None else None,
                "in_tokens": in_est,                       # tokenizer estimate (prefix cache does not hide it)
                "in_tokens_ollama": r.prompt_eval_count or 0,
                "out_tokens": r.eval_count or 0,
                "wall_s": wall,
                "load_s": (r.load_duration or 0) / 1e9,
                "truncated_risk": in_est >= o["num_ctx"] - 64,
                "model": model,
            }
        except Exception as e:  # network / model load / server errors
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{role} ({model}) failed after retries: {last_err}")


_OPENAI = None
_OPENAI_LOCK = threading.Lock()
_USAGE_LOCK = threading.Lock()


def usage_cost(cfg: dict, model: str, usage: dict | None) -> float | None:
    pricing = cfg.get("pricing", {})
    rates = pricing.get("models", {}).get(model, {})
    if (usage is None or not pricing.get("source") or not pricing.get("effective_date")
            or any(rates.get(k) is None for k in ("input", "cached_input", "output"))):
        return None
    if any(not isinstance(rates[k], (int, float)) or rates[k] < 0
           or not np.isfinite(rates[k]) for k in ("input", "cached_input", "output")):
        raise ValueError(f"Invalid pricing for {model}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    if not 0 <= cached <= prompt or completion < 0:
        raise ValueError("Invalid provider token usage")
    return ((prompt - cached) * rates["input"] + cached * rates["cached_input"]
            + completion * rates["output"]) / 1_000_000


def log_usage(cfg: dict, row: dict) -> None:
    if cfg.get("openai", {}).get("usage_ledger", False):
        with _USAGE_LOCK:
            append_jsonl(work(cfg, "usage", "api_calls.jsonl"), [row])


def _llm_openai(cfg: dict, role: str, model: str, messages: list[dict], schema, seed, max_tokens) -> dict:
    """OpenAI backend for models configured as `openai:<model>`; same return contract as Ollama."""
    from openai import APIConnectionError, APIStatusError, OpenAI

    global _OPENAI
    settings = cfg.get("openai", {})
    with _OPENAI_LOCK:
        if _OPENAI is None:
            _OPENAI = OpenAI(timeout=settings.get("timeout_s", cfg["ollama"]["timeout_s"]),
                             max_retries=0)  # reads OPENAI_API_KEY
    o = cfg["ollama"]
    reasoning = model.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))
    kw = {}
    if reasoning:
        # reasoning tokens count against the completion cap, so leave headroom
        kw["max_completion_tokens"] = (max_tokens or 1024) * 8 + 2048
        kw["reasoning_effort"] = cfg.get("openai", {}).get("reasoning_effort", "medium")
    else:
        kw["temperature"] = 0
        kw["seed"] = cfg["seed"] if seed is None else seed
        if max_tokens:
            kw["max_tokens"] = max_tokens
    if schema is not None:
        kw["response_format"] = {"type": "json_schema",
                                 "json_schema": {"name": "response", "schema": schema, "strict": False}}
    attempts = settings.get("max_retries", o.get("max_retries", 3))
    if attempts < 1:
        raise ValueError("OpenAI max_retries must be at least 1")
    started = time.perf_counter()
    call_id = uuid.uuid4().hex
    for attempt in range(attempts):
        try:
            t0 = time.perf_counter()
            r = _OPENAI.chat.completions.create(model=model, messages=messages, **kw)
            wall = time.perf_counter() - t0
            content = r.choices[0].message.content or ""
            in_est = sum(ntok(cfg, m["content"]) for m in messages)
            u = r.usage
            usage = None
            if u is not None:
                usage = u.model_dump() if hasattr(u, "model_dump") else {
                    "prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens}
            cost = usage_cost(cfg, f"openai:{model}", usage)
            total_wall = time.perf_counter() - started
            log_usage(cfg, {
                "call_id": call_id, "role": role, "model": f"openai:{model}",
                "attempt": attempt + 1, "status": "ok", "usage": usage,
                "cost_usd": cost, "request_wall_s": wall, "call_wall_s": total_wall,
                "response_id": getattr(r, "id", None), "timestamp": time.time(),
            })
            return {
                "content": content,
                "json": parse_json(content) if schema is not None else None,
                "in_tokens": in_est,
                "in_tokens_ollama": u.prompt_tokens if u else 0,
                "out_tokens": u.completion_tokens if u else 0,
                "wall_s": total_wall,
                "request_wall_s": wall,
                "retry_wall_s": total_wall - wall,
                "attempts": attempt + 1,
                "usage": usage,
                "cost_usd": cost,
                "call_id": call_id,
                "finish_reason": getattr(r.choices[0], "finish_reason", None),
                "load_s": 0.0,
                "truncated_risk": False,
                "model": f"openai:{model}",
            }
        except (APIConnectionError, APIStatusError) as exc:
            log_usage(cfg, {
                "call_id": call_id, "role": role, "model": f"openai:{model}",
                "attempt": attempt + 1, "status": "error", "usage": None,
                "cost_usd": None, "error_type": type(exc).__name__,
                "request_wall_s": time.perf_counter() - t0, "timestamp": time.time(),
            })
            retryable = isinstance(exc, APIConnectionError) or (
                isinstance(exc, APIStatusError) and
                (exc.status_code in (408, 409, 429) or exc.status_code >= 500))
            cause = exc.__cause__
            detail = f"{type(exc).__name__}: {exc}"
            if cause is not None:
                detail += f"; cause={type(cause).__name__}: {cause}"
            if not retryable or attempt + 1 == attempts:
                raise RuntimeError(
                    f"{role} (openai:{model}) failed after {attempt + 1} attempts: {detail}"
                ) from exc
            delay = min(60.0, 2.0 ** (attempt + 1)) + random.uniform(0, 1)
            if isinstance(exc, APIStatusError):
                retry_after = exc.response.headers.get("retry-after")
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass  # HTTP-date headers use the exponential backoff instead.
            logging.getLogger(__name__).warning(
                "%s (openai:%s) attempt %s/%s failed: %s; retrying in %.1fs",
                role, model, attempt + 1, attempts, detail, delay)
            time.sleep(delay)


def unload_ollama_models(cfg: dict, except_model: str | None = None) -> None:
    """Explicitly tell Ollama to unload unused models from memory to prevent memory bloat."""
    try:
        import urllib.request
        host = cfg["ollama"]["host"]
        req = urllib.request.Request(f"{host}/api/ps")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
        for m in data.get("models", []):
            name = m.get("model") or m.get("name")
            if name and name != except_model:
                data_post = json.dumps({"model": name, "keep_alive": 0}).encode()
                for endpoint in ("/api/chat", "/api/generate"):
                    try:
                        req_post = urllib.request.Request(f"{host}{endpoint}", data=data_post, headers={"Content-Type": "application/json"})
                        urllib.request.urlopen(req_post, timeout=5)
                    except Exception:
                        pass
    except Exception:
        pass


def free_memory() -> None:
    """Collects Python garbage and purges PyTorch MPS allocations."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


def warmup(cfg: dict, role: str) -> float:
    """Load the model before timing so load_duration never pollutes latency.
    Unloads any other model first to ensure only one LLM resides in unified memory."""
    target_model = cfg["models"][role]
    unload_ollama_models(cfg, except_model=target_model)
    free_memory()
    r = llm(cfg, role, [{"role": "user", "content": "Reply with OK."}], max_tokens=2)
    return r["load_s"]


# ---------------------------------------------------------------- text helpers
def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


def quote_in_text(quote: str, text: str, min_chars: int = 15) -> bool:
    q = norm_ws(quote).strip(" .\"'")
    return len(q) >= min_chars and q in norm_ws(text)


def passage_text(p: dict) -> str:
    return f"{p['header']}\n{p['text']}"


def options_block(q: dict) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(q["options"], start=1))
