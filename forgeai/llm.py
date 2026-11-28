"""
forgeai/llm.py
──────────────
Single-file LLM provider abstraction.

Responsibilities
----------------
1. Provider switch: ollama | groq | gemini (read from config.yaml / env).
2. Uniform call interface: `call_llm(prompt, model, call_type, …) -> str`.
3. JSON repair and retry (up to `max_json_repair` attempts).
4. Per-call latency + token logging → LLMCallLog appended to a run log.
5. Schema-validated structured output via Pydantic (parse_structured).

Failure modes
-------------
- Provider unreachable → raises LLMError with provider info.
- JSON parse failure after all retries → raises LLMJSONError with raw text.
- Timeout → raises LLMTimeoutError.
"""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, TypeVar

import httpx
import yaml
from pydantic import BaseModel, ValidationError

from forgeai.schemas import LLMCallLog, Provider

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


# ─────────────────────────── Custom exceptions ───────────────────────────────


class LLMError(Exception):
    """Base class for LLM-layer errors."""


class LLMTimeoutError(LLMError):
    """LLM call timed out."""


class LLMJSONError(LLMError):
    """JSON could not be parsed/repaired after all retries."""

    def __init__(self, msg: str, raw: str = "") -> None:
        super().__init__(msg)
        self.raw = raw


# ─────────────────────────── Config loader ───────────────────────────────────


def _load_config() -> dict[str, Any]:
    """Load config.yaml, expanding env-var references like ${VAR}."""
    import os

    try:
        with open("config.yaml", encoding="utf-8") as fh:
            raw = fh.read()
    except FileNotFoundError:
        # Fallback for tests that run from a different cwd
        import pathlib

        root = pathlib.Path(__file__).parent.parent
        with open(root / "config.yaml", encoding="utf-8") as fh:
            raw = fh.read()

    # Expand ${VAR} references
    def _expand(match: re.Match[str]) -> str:
        return os.environ.get(match.group(1), match.group(0))

    raw = re.sub(r"\$\{(\w+)\}", _expand, raw)
    return yaml.safe_load(raw)  # type: ignore[no-any-return]


_CONFIG: dict[str, Any] | None = None


def get_config() -> dict[str, Any]:
    """Return the cached config dict."""
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = _load_config()
    return _CONFIG


def reset_config() -> None:
    """Reset cached config (useful in tests)."""
    global _CONFIG
    _CONFIG = None


# ─────────────────────────── Provider helpers ────────────────────────────────


def _get_provider() -> Provider:
    import os

    cfg = get_config()
    raw = os.environ.get("LLM_PROVIDER", cfg.get("llm", {}).get("provider", "ollama"))
    return Provider(raw)


def _get_base_url() -> str:
    import os

    cfg = get_config()
    val = os.environ.get(
        "OLLAMA_BASE_URL",
        cfg.get("llm", {}).get("base_url", "http://127.0.0.1:11500"),
    )
    if not val or val.startswith("${"):
        return "http://127.0.0.1:11500"
    return val


def _get_keep_alive() -> str:
    return get_config().get("llm", {}).get("keep_alive", "10m")


def _get_timeout(call_type: str = "default") -> float:
    cfg = get_config()
    timeouts = cfg.get("llm", {}).get("timeouts", {})
    if call_type == "embed":
        return float(timeouts.get("embed_seconds", 30))
    return float(timeouts.get("default_seconds", 90))


def _get_max_retries() -> int:
    cfg = get_config()
    return int(cfg.get("llm", {}).get("retries", {}).get("max_llm_retries", 3))


def _get_max_json_repair() -> int:
    cfg = get_config()
    return int(cfg.get("llm", {}).get("retries", {}).get("max_json_repair", 2))


def _get_token_cap(call_type: str) -> int:
    cfg = get_config()
    caps = cfg.get("llm", {}).get("token_caps", {})
    return int(caps.get(call_type, 512))


# ─────────────────────────── Ollama backend ──────────────────────────────────


def _call_ollama(
    prompt: str,
    model: str,
    max_tokens: int,
    system: str | None = None,
    temperature: float = 0.2,
    timeout: float = 90.0,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """
    Call the Ollama /api/generate endpoint.

    Returns (text, prompt_tokens, completion_tokens).
    Raises LLMTimeoutError or LLMError on failure.
    """
    base_url = _get_base_url().rstrip("/")
    url = f"{base_url}/api/generate"
    payload: dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": _get_keep_alive(),
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,
        },
    }
    if json_schema is not None:
        payload["format"] = json_schema
    if system:
        payload["system"] = system

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(f"Ollama timed out after {timeout}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Ollama HTTP error: {exc}") from exc

    data = resp.json()
    text: str = data.get("response", "")
    prompt_tokens: int = data.get("prompt_eval_count", 0)
    completion_tokens: int = data.get("eval_count", 0)
    return text, prompt_tokens, completion_tokens


# ─────────────────────────── Groq backend ────────────────────────────────────


def _call_groq(
    prompt: str,
    model: str,
    max_tokens: int,
    system: str | None = None,
    temperature: float = 0.2,
    timeout: float = 90.0,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Call Groq chat completion API."""
    import os

    try:
        from groq import Groq  # type: ignore[import-untyped]
    except ImportError as exc:
        raise LLMError("groq package not installed") from exc

    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        raise LLMError("GROQ_API_KEY not set")

    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    client = Groq(api_key=api_key, timeout=timeout)
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_schema is not None:
        create_kwargs["response_format"] = {"type": "json_object"}
    try:
        resp = client.chat.completions.create(**create_kwargs)
    except Exception as exc:
        raise LLMError(f"Groq error: {exc}") from exc

    text = resp.choices[0].message.content or ""
    usage = resp.usage
    return text, usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0


# ─────────────────────────── Gemini backend ──────────────────────────────────


def _call_gemini(
    prompt: str,
    model: str,
    max_tokens: int,
    system: str | None = None,
    temperature: float = 0.2,
    timeout: float = 90.0,  # noqa: ARG001
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, int, int]:
    """Call Google Gemini API."""
    import os

    try:
        import google.generativeai as genai  # type: ignore[import-untyped]
    except ImportError as exc:
        raise LLMError("google-generativeai package not installed") from exc

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise LLMError("GEMINI_API_KEY not set")

    genai.configure(api_key=api_key)
    cfg_kwargs: dict[str, Any] = {
        "max_output_tokens": max_tokens,
        "temperature": temperature,
    }
    if json_schema is not None:
        cfg_kwargs["response_mime_type"] = "application/json"
    gen_config = genai.types.GenerationConfig(**cfg_kwargs)  # type: ignore[attr-defined]

    full_prompt = f"{system}\n\n{prompt}" if system else prompt
    gen_model = genai.GenerativeModel(model, generation_config=gen_config)  # type: ignore[attr-defined]
    try:
        resp = gen_model.generate_content(full_prompt)
    except Exception as exc:
        raise LLMError(f"Gemini error: {exc}") from exc

    text = resp.text or ""
    # Gemini doesn't always expose token counts in basic API
    return text, 0, 0


# ─────────────────────────── HuggingFace Transformers backend ────────────────

_HF_MODEL_CACHE: dict[str, Any] = {}


def _get_hf_pipeline(model_id: str) -> Any:
    """Load (and cache) a HuggingFace text-generation pipeline."""
    if model_id not in _HF_MODEL_CACHE:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore[import-untyped]
        except ImportError as exc:
            raise LLMError("transformers/torch not installed") from exc

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if device == "cuda":
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
            )
            _HF_MODEL_CACHE[model_id] = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            )
            _HF_MODEL_CACHE[model_id] = pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device=-1,
            )
        logger.info("HF pipeline loaded: %s on %s", model_id, device)
    return _HF_MODEL_CACHE[model_id]


try:
    import spaces  # type: ignore[import-untyped]

    _gpu_decorator = spaces.GPU(duration=120)
except ImportError:

    def _gpu_decorator(fn: Any) -> Any:  # type: ignore[misc]
        return fn


def _hf_infer_impl(
    full_prompt: str,
    model_id: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Run HuggingFace text-generation inference directly on the active device."""
    pipe = _get_hf_pipeline(model_id)
    out = pipe(
        full_prompt,
        max_new_tokens=max_new_tokens,
        temperature=max(temperature, 0.01),
        do_sample=True,
        pad_token_id=pipe.tokenizer.eos_token_id,
    )
    generated = out[0]["generated_text"]
    if generated.startswith(full_prompt):
        generated = generated[len(full_prompt) :]
    return generated.strip()


@_gpu_decorator
def _hf_infer(
    full_prompt: str,
    model_id: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """Run HuggingFace text-generation inference (uses ZeroGPU on HF Spaces)."""
    return _hf_infer_impl(full_prompt, model_id, max_new_tokens, temperature)


def _call_huggingface(
    prompt: str,
    model: str,
    max_tokens: int,
    system: str | None = None,
    temperature: float = 0.2,
    timeout: float = 120.0,  # noqa: ARG001
    json_schema: dict[str, Any] | None = None,  # noqa: ARG001
) -> tuple[str, int, int]:
    """
    Call a HuggingFace model via transformers pipeline.
    Uses @spaces.GPU on HF Spaces automatically via _hf_infer, or runs directly
    if already inside an active CUDA / @spaces.GPU context.
    """
    full_prompt = f"System: {system}\n\nUser: {prompt}\n\nAssistant:" if system else f"User: {prompt}\n\nAssistant:"

    try:
        import torch

        if torch.cuda.is_available():
            text = _hf_infer_impl(full_prompt, model, max_tokens, temperature)
        else:
            text = _hf_infer(full_prompt, model, max_tokens, temperature)
    except Exception as exc:
        raise LLMError(f"HuggingFace inference error: {exc}") from exc

    # Approximate token counts
    prompt_tokens = len(full_prompt.split())
    completion_tokens = len(text.split())
    return text, prompt_tokens, completion_tokens


# ─────────────────────────── Core call_llm ───────────────────────────────────


def call_llm(
    prompt: str,
    model: str,
    call_type: str = "default",
    system: str | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    provider: Provider | None = None,
    call_logs: list[LLMCallLog] | None = None,
    json_schema: dict[str, Any] | None = None,
) -> str:
    """
    Unified LLM call with retry, timeout, and latency logging.

    Parameters
    ----------
    prompt      : user-side prompt text
    model       : model name (e.g. "qwen2.5:7b")
    call_type   : used to look up token cap from config (e.g. "agent_answer")
    system      : optional system prompt
    temperature : sampling temperature
    max_tokens  : override token cap; if None, uses config cap for call_type
    provider    : override provider; if None, reads from config/env
    call_logs   : if provided, append an LLMCallLog record

    Returns
    -------
    str : raw text from the LLM

    Raises
    ------
    LLMError / LLMTimeoutError on unrecoverable failure after retries.
    """
    if max_tokens is None:
        max_tokens = _get_token_cap(call_type)

    resolved_provider = provider or _get_provider()
    timeout = _get_timeout(call_type)
    max_retries = _get_max_retries()

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            if resolved_provider == Provider.OLLAMA:
                text, ptok, ctok = _call_ollama(
                    prompt, model, max_tokens, system, temperature, timeout, json_schema=json_schema
                )
            elif resolved_provider == Provider.GROQ:
                text, ptok, ctok = _call_groq(
                    prompt, model, max_tokens, system, temperature, timeout, json_schema=json_schema
                )
            elif resolved_provider == Provider.GEMINI:
                text, ptok, ctok = _call_gemini(
                    prompt, model, max_tokens, system, temperature, timeout, json_schema=json_schema
                )
            elif resolved_provider == Provider.HUGGINGFACE:
                text, ptok, ctok = _call_huggingface(
                    prompt, model, max_tokens, system, temperature, timeout, json_schema=json_schema
                )
            else:
                raise LLMError(f"Unknown provider: {resolved_provider}")

            latency_ms = (time.perf_counter() - t0) * 1000
            logger.debug(
                "LLM call ok provider=%s model=%s call_type=%s ptok=%d ctok=%d lat=%.0fms",
                resolved_provider,
                model,
                call_type,
                ptok,
                ctok,
                latency_ms,
            )

            if call_logs is not None:
                call_logs.append(
                    LLMCallLog(
                        provider=resolved_provider.value,
                        model=model,
                        prompt_tokens=ptok,
                        completion_tokens=ctok,
                        latency_ms=latency_ms,
                        call_type=call_type,
                        success=True,
                    )
                )
            return text

        except LLMTimeoutError:
            raise  # don't retry timeouts
        except LLMError as exc:
            last_exc = exc
            logger.warning("LLM attempt %d/%d failed: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                # Longer backoff on 429 rate limits (parse retry-after seconds if present)
                msg = str(exc)
                is_rate_limit = "429" in msg or "rate limit" in msg.lower()
                if is_rate_limit:
                    m_wait = re.search(r"try again in\s+([0-9.]+)s", msg, re.IGNORECASE)
                    wait_s = (float(m_wait.group(1)) + 1.0) if m_wait else (15.0 * attempt)
                    time.sleep(min(wait_s, 60.0))
                else:
                    time.sleep(1.5 * attempt)

    if call_logs is not None:
        call_logs.append(
            LLMCallLog(
                provider=resolved_provider.value,
                model=model,
                call_type=call_type,
                success=False,
            )
        )
    raise LLMError(f"All {max_retries} LLM attempts failed: {last_exc}") from last_exc


# ─────────────────────────── JSON utilities ──────────────────────────────────


def _extract_json_block(text: str) -> str:
    """
    Extract the first JSON object or array from text, tolerating markdown
    code fences and surrounding prose.
    """
    # Remove markdown fences
    text = re.sub(r"```(?:json)?\s*", "", text).strip()

    # Try to find {...} or [...] — whichever starts earliest in text
    candidates: list[tuple[int, str, str]] = []
    for start_char, end_char in [("{", "}"), ("[", "]")]:
        idx = text.find(start_char)
        if idx != -1:
            candidates.append((idx, start_char, end_char))
    candidates.sort(key=lambda x: x[0])

    for start, start_char, end_char in candidates:
        depth = 0
        in_string = False
        escape_next = False
        for i, ch in enumerate(text[start:], start=start):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"' and not escape_next:
                in_string = not in_string
            if not in_string:
                if ch == start_char:
                    depth += 1
                elif ch == end_char:
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1]
    return text


def _repair_json(raw: str) -> str:
    """
    Attempt lightweight JSON repairs:
    - trailing commas before ] or }
    - single-quoted strings → double-quoted
    - True/False/None → JSON equivalents
    """
    text = raw.strip()
    text = re.sub(r",\s*([}\]])", r"\1", text)             # trailing commas
    text = re.sub(r"(?<![\\])\'", '"', text)               # single → double quotes
    text = re.sub(r"\bTrue\b", "true", text)
    text = re.sub(r"\bFalse\b", "false", text)
    text = re.sub(r"\bNone\b", "null", text)
    return text


def parse_json(
    text: str,
    call_logs: list[LLMCallLog] | None = None,
) -> Any:
    """
    Parse JSON from an LLM response, with repair retries.

    Raises LLMJSONError if parsing still fails after repairs.
    """
    extracted = _extract_json_block(text)
    try:
        return json.loads(extracted)
    except json.JSONDecodeError:
        pass

    repaired = _repair_json(extracted)
    try:
        result = json.loads(repaired)
        if call_logs:
            # patch the last log to show repair happened
            if call_logs:
                call_logs[-1] = call_logs[-1].model_copy(update={"repair_attempts": 1})
        return result
    except json.JSONDecodeError as exc:
        raise LLMJSONError(
            f"JSON parse failed after repair: {exc}", raw=text
        ) from exc


def parse_structured(
    text: str,
    schema: type[T],
    call_logs: list[LLMCallLog] | None = None,
) -> T:
    """
    Parse an LLM response into a Pydantic model.

    Tries JSON parsing + repair, then Pydantic validation.
    If the model returned a single-element list `[obj]`, unwraps it as a repair.
    Raises LLMJSONError or ValidationError on failure.
    """
    data = parse_json(text, call_logs=call_logs)
    if isinstance(data, list):
        if len(data) == 1 and isinstance(data[0], dict):
            data = data[0]
            if call_logs:
                call_logs[-1] = call_logs[-1].model_copy(
                    update={"repair_attempts": call_logs[-1].repair_attempts + 1}
                )
        else:
            raise LLMJSONError(
                f"Expected JSON object for {schema.__name__}, got list of length {len(data)}",
                raw=text,
            )
    try:
        return schema.model_validate(data)
    except ValidationError as exc:
        raise LLMJSONError(
            f"Pydantic validation failed: {exc}", raw=text
        ) from exc


# ─────────────────────────── Structured call (combined) ──────────────────────


def call_llm_structured(
    prompt: str,
    model: str,
    schema: type[T],
    call_type: str = "default",
    system: str | None = None,
    temperature: float = 0.1,
    max_tokens: int | None = None,
    provider: Provider | None = None,
    call_logs: list[LLMCallLog] | None = None,
    max_repair_attempts: int | None = None,
) -> T:
    """
    Call LLM and parse the result into a Pydantic model, with JSON
    repair-and-retry.

    On each repair attempt the model is re-prompted with the broken JSON
    and asked to fix it.

    Raises LLMJSONError if all repair attempts fail.
    """
    max_repair = max_repair_attempts or _get_max_json_repair()
    json_schema = schema.model_json_schema()

    raw = call_llm(
        prompt,
        model,
        call_type=call_type,
        system=system,
        temperature=temperature,
        max_tokens=max_tokens,
        provider=provider,
        call_logs=call_logs,
        json_schema=json_schema,
    )

    for attempt in range(max_repair + 1):
        try:
            return parse_structured(raw, schema, call_logs=call_logs)
        except (LLMJSONError, ValidationError) as exc:
            if attempt >= max_repair:
                raise LLMJSONError(
                    f"Structured parse failed after {max_repair} repairs: {exc}", raw=raw
                ) from exc

            logger.warning(
                "JSON repair attempt %d/%d. Error: %s", attempt + 1, max_repair, exc
            )
            schema_str = json.dumps(json_schema, indent=2)
            repair_prompt = (
                f"The following JSON is invalid. Repair it so it matches the schema below.\n"
                f"Return ONLY valid JSON, no prose.\n\n"
                f"Schema:\n{schema_str}\n\n"
                f"Broken JSON:\n{raw}"
            )
            raw = call_llm(
                repair_prompt,
                model,
                call_type=call_type,
                system=None,
                temperature=0.0,
                max_tokens=max_tokens,
                provider=provider,
                call_logs=call_logs,
                json_schema=json_schema,
            )

    # Unreachable but satisfies mypy
    raise LLMJSONError("Unexpected exit from repair loop", raw=raw)


# ─────────────────────────── Embeddings ──────────────────────────────────────


_ST_MODEL_CACHE: dict[str, Any] = {}

_DEFAULT_PROVIDER_MODELS: dict[str, dict[str, str]] = {
    "groq": {
        "agent": "openai/gpt-oss-20b",
        "judge": "qwen/qwen3.8-27b",
        "eval_gen": "qwen/qwen3.8-27b",
        "embeddings": "all-MiniLM-L6-v2",
    },
    "gemini": {
        "agent": "gemini-3.8-flash",
        "judge": "gemini-3.8-flash",
        "eval_gen": "gemini-3.8-flash",
        "embeddings": "all-MiniLM-L6-v2",
    },
}


def _embed_sentence_transformers(texts: list[str], model_name: str) -> list[list[float]]:
    """Local CPU embedding fallback using sentence-transformers when Ollama is unused."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise LLMError(
            "sentence-transformers is required for embeddings when provider != ollama"
        ) from exc

    if model_name not in _ST_MODEL_CACHE:
        _ST_MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    st_model = _ST_MODEL_CACHE[model_name]
    vectors = st_model.encode(texts, convert_to_numpy=True)
    return [vec.tolist() for vec in vectors]


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    """
    Embed a list of texts.

    Uses Ollama's /api/embed when provider is 'ollama', and falls back to
    local sentence-transformers for 'groq' / 'gemini' so no Ollama server is required.
    """
    resolved_provider = _get_provider()
    if resolved_provider != Provider.OLLAMA:
        embed_model = model or get_model_for_role("embeddings", provider=resolved_provider)
        return _embed_sentence_transformers(texts, embed_model)

    cfg = get_config()
    embed_model = model or cfg.get("llm", {}).get("models", {}).get(
        "embeddings", "nomic-embed-text"
    )
    base_url = _get_base_url().rstrip("/")
    timeout = _get_timeout("embed")

    url = f"{base_url}/api/embed"
    payload = {"model": embed_model, "input": texts}

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LLMTimeoutError(f"Embedding timed out after {timeout}s") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"Embed HTTP error: {exc}") from exc

    data = resp.json()
    embeddings: list[list[float]] = data.get("embeddings", [])
    if len(embeddings) != len(texts):
        raise LLMError(
            f"Embedding count mismatch: got {len(embeddings)}, expected {len(texts)}"
        )
    return embeddings


def get_model_for_role(role: str, provider: Provider | None = None) -> str:
    """
    Return the configured model name for a pipeline role and provider.

    Roles: agent, judge, eval_gen, embeddings, spare_judge
    """
    resolved = provider or _get_provider()
    cfg = get_config()
    llm_cfg = cfg.get("llm", {})

    if resolved != Provider.OLLAMA:
        prov_models = llm_cfg.get("provider_models", {}).get(resolved.value, {})
        if role in prov_models:
            return str(prov_models[role])
        defaults = _DEFAULT_PROVIDER_MODELS.get(resolved.value, {})
        if role in defaults:
            return defaults[role]

    models: dict[str, str] = llm_cfg.get("models", {})
    return models.get(role, "qwen2.5:7b")
