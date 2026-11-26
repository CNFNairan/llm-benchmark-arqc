"""
Cliente assíncrono para API compatível com OpenAI do Bionic (porta 1235)
e LM Studio (porta 1234), com streaming SSE e cálculo preciso de TTFT,
tempo de geração (decode) e tokens/s.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Optional

import httpx


DEFAULT_API_URL = "http://localhost:1235/v1"
FALLBACK_API_URL = "http://localhost:1234/v1"


@dataclass
class ApiStatus:
    connected: bool
    api_url: str
    model_id: Optional[str] = None
    models: list[str] | None = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InferenceMetrics:
    ttft_ms: float
    decode_time_s: float
    total_time_s: float
    tokens_generated: int
    tokens_per_second: float
    token_source: str  # 'API (usage)', 'API (stats)', 'Fallback (chunks)'
    prompt_tokens: Optional[int] = None
    chunks_received: int = 0
    response_text: str = ""
    model_used: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_api_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return DEFAULT_API_URL
    if not cleaned.startswith(("http://", "https://")):
        cleaned = "http://" + cleaned
    if not cleaned.endswith("/v1"):
        cleaned = cleaned + "/v1"
    return cleaned


async def check_api_models(api_url: str, timeout: float = 2.5) -> ApiStatus:
    """Consulta GET /v1/models para detectar status da conexão e modelo carregado."""
    base = normalize_api_url(api_url)
    url = f"{base}/models"
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            resp = await client.get(url)
            if resp.status_code != 200:
                return ApiStatus(
                    connected=False,
                    api_url=base,
                    models=[],
                    error=f"Servidor respondeu HTTP {resp.status_code} em {url}.",
                )
            payload = resp.json()
            raw_models = payload.get("data", []) if isinstance(payload, dict) else []
            model_ids = [
                str(m.get("id"))
                for m in raw_models
                if isinstance(m, dict) and m.get("id")
            ]
            # Filtra modelos de embedding caso existam, priorizando o LLM carregado
            chat_models = [m for m in model_ids if "embed" not in m.lower()]
            selected = chat_models[0] if chat_models else (model_ids[0] if model_ids else None)

            if not selected:
                return ApiStatus(
                    connected=True,
                    api_url=base,
                    model_id=None,
                    models=[],
                    error="Servidor conectado, mas nenhum modelo está carregado no Bionic / LM Studio.",
                )

            return ApiStatus(
                connected=True,
                api_url=base,
                model_id=selected,
                models=model_ids,
                error=None,
            )
    except httpx.ConnectError:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            error=f"Não foi possível conectar em {base}. Verifique se o servidor local do Bionic (1235) ou LM Studio (1234) está ligado.",
        )
    except httpx.TimeoutException:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            error=f"Tempo esgotado ao consultar {url}.",
        )
    except Exception as exc:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            error=f"Erro ao consultar {url}: {exc}",
        )


async def auto_detect_api() -> ApiStatus:
    """Tenta porta 1235 (Bionic) primeiro e faz fallback para 1234 (LM Studio)."""
    status_1235 = await check_api_models(DEFAULT_API_URL, timeout=1.5)
    if status_1235.connected:
        return status_1235
    status_1234 = await check_api_models(FALLBACK_API_URL, timeout=1.5)
    if status_1234.connected:
        return status_1234
    return ApiStatus(
        connected=False,
        api_url=DEFAULT_API_URL,
        models=[],
        error="Nenhum servidor local encontrado nas portas 1235 (Bionic) ou 1234 (LM Studio).",
    )


async def run_streaming_completion(
    api_url: str,
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 512,
    seed: int = 42,
    top_p: float = 1.0,
    on_token: Optional[Callable[[str, int, float], Awaitable[None]]] = None,
    cancel_event: Optional[asyncio.Event] = None,
) -> InferenceMetrics:
    """
    Executa POST /v1/chat/completions com stream=true (stateless, sem histórico).
    Calcula TTFT (ms), tempo de decode (s), tempo total (s) e tokens/s.
    """
    base = normalize_api_url(api_url)
    url = f"{base}/chat/completions"

    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": prompt})

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "seed": seed,
    }

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None

    chunks_with_text = 0
    accumulated_text: list[str] = []
    usage_info: Optional[dict[str, Any]] = None
    stats_info: Optional[dict[str, Any]] = None
    reported_model = model_id

    timeout = httpx.Timeout(connect=10.0, read=300.0, write=15.0, pool=10.0)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json=payload) as response:
                if response.status_code != 200:
                    body = await response.aread()
                    detail = body.decode("utf-8", errors="ignore")[:300]
                    raise RuntimeError(
                        f"API retornou HTTP {response.status_code} em {url}. Detalhe: {detail}"
                    )

                async for raw_line in response.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise asyncio.CancelledError("Execução abortada pelo usuário.")

                    line = raw_line.strip()
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue

                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk_json = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    if not isinstance(chunk_json, dict):
                        continue

                    if chunk_json.get("model"):
                        reported_model = str(chunk_json["model"])

                    # Captura usage e stats (LM Studio / llama.cpp / Bionic)
                    if isinstance(chunk_json.get("usage"), dict):
                        usage_info = chunk_json["usage"]
                    if isinstance(chunk_json.get("stats"), dict):
                        stats_info = chunk_json["stats"]

                    choices = chunk_json.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        text_piece = delta.get("content")
                        if not text_piece:
                            # Suporte a modelos de raciocínio que emitem reasoning_content
                            text_piece = delta.get("reasoning_content")

                        if text_piece:
                            now = time.perf_counter()
                            if t_first_token is None:
                                t_first_token = now
                            t_last_token = now
                            chunks_with_text += 1
                            accumulated_text.append(text_piece)

                            if on_token is not None:
                                elapsed = now - t_start
                                await on_token(text_piece, chunks_with_text, elapsed)

    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Falha de conexão com {url}. Verifique se o servidor do Bionic/LM Studio está rodando."
        ) from exc
    except httpx.ReadTimeout as exc:
        raise RuntimeError(
            "Timeout aguardando resposta do modelo. O modelo pode estar travado ou sobrecarregado."
        ) from exc

    t_end = time.perf_counter()
    total_time_s = max(t_end - t_start, 1e-6)

    if t_first_token is not None:
        ttft_ms = (t_first_token - t_start) * 1000.0
        decode_end = t_last_token if t_last_token is not None else t_end
        decode_time_s = max(decode_end - t_first_token, 0.0)
    else:
        ttft_ms = total_time_s * 1000.0
        decode_time_s = 0.0

    # Determina tokens gerados, tokens/s e origem do cálculo
    tokens_generated = chunks_with_text
    prompt_tokens: Optional[int] = None
    tokens_per_second = 0.0
    token_source = "Fallback (chunks)"

    if usage_info and usage_info.get("completion_tokens") is not None:
        tokens_generated = int(usage_info["completion_tokens"])
        if usage_info.get("prompt_tokens") is not None:
            prompt_tokens = int(usage_info["prompt_tokens"])
        token_source = "API (usage)"
        denom = decode_time_s if decode_time_s > 0.01 else total_time_s
        tokens_per_second = tokens_generated / denom if denom > 0 else 0.0
    elif stats_info and (
        stats_info.get("predicted_tokens_count") is not None
        or stats_info.get("tokens_per_second") is not None
    ):
        if stats_info.get("predicted_tokens_count") is not None:
            tokens_generated = int(stats_info["predicted_tokens_count"])
        if stats_info.get("prompt_tokens_count") is not None:
            prompt_tokens = int(stats_info["prompt_tokens_count"])
        token_source = "API (stats)"
        if stats_info.get("tokens_per_second") is not None:
            tokens_per_second = float(stats_info["tokens_per_second"])
        else:
            denom = decode_time_s if decode_time_s > 0.01 else total_time_s
            tokens_per_second = tokens_generated / denom if denom > 0 else 0.0
    else:
        denom = decode_time_s if decode_time_s > 0.01 else total_time_s
        tokens_per_second = tokens_generated / denom if denom > 0 else 0.0

    return InferenceMetrics(
        ttft_ms=round(ttft_ms, 1),
        decode_time_s=round(decode_time_s, 3),
        total_time_s=round(total_time_s, 3),
        tokens_generated=tokens_generated,
        tokens_per_second=round(tokens_per_second, 2),
        token_source=token_source,
        prompt_tokens=prompt_tokens,
        chunks_received=chunks_with_text,
        response_text="".join(accumulated_text),
        model_used=reported_model,
    )
