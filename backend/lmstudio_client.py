"""
Cliente assíncrono para API compatível com OpenAI do Bionic (porta 1235)
e LM Studio (porta 1234), com streaming SSE e cálculo preciso de TTFT,
tempo de geração (decode) e tokens/s.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Optional

import httpx


DEFAULT_API_URL = "http://localhost:1235/v1"
FALLBACK_API_URL = "http://localhost:1234/v1"


@dataclass
class ModelInfo:
    id: str
    loaded: Optional[bool] = None
    state_label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ApiStatus:
    connected: bool
    api_url: str
    model_id: Optional[str] = None
    models: list[str] | None = None
    models_info: list[dict[str, Any]] | None = None
    models_source: str = "v1"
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
    resposta_completa: str = ""
    reasoning_content: str = ""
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


def _api_origin(api_url: str) -> str:
    """Extrai a origem base (sem /v1) para consultar endpoints estendidos como /api/v0/models."""
    base = normalize_api_url(api_url)
    if base.endswith("/v1"):
        return base[:-3]
    return base


async def check_api_models(api_url: str, timeout: float = 3.0) -> ApiStatus:
    """
    Lista todos os modelos disponíveis na máquina via Bionic / LM Studio.
    Tenta primeiro o endpoint estendido GET /api/v0/models (para saber quais
    estão carregados na memória vs. no disco) e faz fallback transparente para
    GET /v1/models. Ignora modelos puramente de embedding.
    """
    base = normalize_api_url(api_url)
    origin = _api_origin(base)
    v0_url = f"{origin}/api/v0/models"
    v1_url = f"{base}/models"

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            models_info: list[ModelInfo] = []
            source = "v1"

            # 1. Tenta /api/v0/models (LM Studio / Bionic estendido)
            try:
                v0_resp = await client.get(v0_url)
                if v0_resp.status_code == 200:
                    v0_payload = v0_resp.json()
                    raw_v0 = v0_payload.get("data", []) if isinstance(v0_payload, dict) else []
                    if isinstance(raw_v0, list) and raw_v0:
                        for item in raw_v0:
                            if not isinstance(item, dict) or not item.get("id"):
                                continue
                            m_id = str(item["id"])
                            m_type = str(item.get("type", "")).lower()
                            if m_type == "embeddings" or "embed" in m_id.lower():
                                continue
                            raw_state = str(item.get("state", "")).lower()
                            if raw_state == "loaded":
                                loaded: Optional[bool] = True
                                state_label = "carregado"
                            elif raw_state in ("not-loaded", "unloaded", "available"):
                                loaded = False
                                state_label = "no disco"
                            else:
                                loaded = None
                                state_label = ""
                            models_info.append(
                                ModelInfo(id=m_id, loaded=loaded, state_label=state_label)
                            )
                        if models_info:
                            source = "v0"
                            # Carregados primeiro, depois ordem alfabética
                            models_info.sort(
                                key=lambda m: (0 if m.loaded is True else 1, m.id.lower())
                            )
            except Exception:
                # Silenciosamente cai para /v1/models
                pass

            # 2. Fallback para /v1/models padrão OpenAI
            if not models_info:
                resp = await client.get(v1_url)
                if resp.status_code != 200:
                    return ApiStatus(
                        connected=False,
                        api_url=base,
                        models=[],
                        models_info=[],
                        error=f"Servidor respondeu HTTP {resp.status_code} em {v1_url}.",
                    )
                payload = resp.json()
                raw_models = payload.get("data", []) if isinstance(payload, dict) else []
                seen: set[str] = set()
                for m in raw_models:
                    if not isinstance(m, dict) or not m.get("id"):
                        continue
                    m_id = str(m["id"])
                    if "embed" in m_id.lower() or m_id in seen:
                        continue
                    seen.add(m_id)
                    models_info.append(ModelInfo(id=m_id, loaded=None, state_label=""))
                source = "v1"

            model_ids = [m.id for m in models_info]
            selected = model_ids[0] if model_ids else None

            if not selected:
                return ApiStatus(
                    connected=True,
                    api_url=base,
                    model_id=None,
                    models=[],
                    models_info=[],
                    models_source=source,
                    error="Servidor conectado, mas nenhum modelo de chat foi encontrado no Bionic / LM Studio.",
                )

            return ApiStatus(
                connected=True,
                api_url=base,
                model_id=selected,
                models=model_ids,
                models_info=[m.to_dict() for m in models_info],
                models_source=source,
                error=None,
            )
    except httpx.ConnectError:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            models_info=[],
            error=f"Não foi possível conectar em {base}. Verifique se o servidor local do Bionic (1235) ou LM Studio (1234) está ligado.",
        )
    except httpx.TimeoutException:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            models_info=[],
            error=f"Tempo esgotado ao consultar {v1_url}.",
        )
    except Exception as exc:
        return ApiStatus(
            connected=False,
            api_url=base,
            models=[],
            models_info=[],
            error=f"Erro ao consultar {v1_url}: {exc}",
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

    # Temperatura sempre travada em 0.0 para reprodutibilidade e mínimo de alucinação
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "seed": seed,
    }

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None

    chunks_with_text = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage_info: Optional[dict[str, Any]] = None
    stats_info: Optional[dict[str, Any]] = None
    reported_model = model_id

    # Timeout generoso (300s) para suportar carregamento sob demanda de modelos grandes do disco para VRAM/RAM
    timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0)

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
                        reasoning_piece = delta.get("reasoning_content") or ""
                        content_piece = delta.get("content") or ""

                        if reasoning_piece:
                            reasoning_parts.append(reasoning_piece)
                        if content_piece:
                            content_parts.append(content_piece)

                        streamed_piece = f"{reasoning_piece}{content_piece}"
                        if streamed_piece:
                            now = time.perf_counter()
                            if t_first_token is None:
                                t_first_token = now
                            t_last_token = now
                            chunks_with_text += 1

                            if on_token is not None:
                                elapsed = now - t_start
                                await on_token(streamed_piece, chunks_with_text, elapsed)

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

    raw_reasoning = "".join(reasoning_parts)
    raw_content = "".join(content_parts)

    if raw_reasoning:
        full_response = (
            f"<think>{raw_reasoning}</think>\n{raw_content}"
            if raw_content
            else f"<think>{raw_reasoning}</think>"
        )
        extracted_reasoning = raw_reasoning
    else:
        full_response = raw_content
        # Caso o modelo emita tags <think>...</think> dentro de content, extrai também para reasoning_content
        think_matches = re.findall(r"<think>(.*?)</think>", raw_content, flags=re.DOTALL)
        extracted_reasoning = "\n".join(m.strip() for m in think_matches if m.strip())

    return InferenceMetrics(
        ttft_ms=round(ttft_ms, 1),
        decode_time_s=round(decode_time_s, 3),
        total_time_s=round(total_time_s, 3),
        tokens_generated=tokens_generated,
        tokens_per_second=round(tokens_per_second, 2),
        token_source=token_source,
        prompt_tokens=prompt_tokens,
        chunks_received=chunks_with_text,
        response_text=full_response,
        resposta_completa=full_response,
        reasoning_content=extracted_reasoning,
        model_used=reported_model,
    )
