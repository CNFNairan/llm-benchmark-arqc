"""
Cliente assíncrono para API do Bionic (porta 1235) e LM Studio (porta 1234),
com streaming SSE, controle de Modo Think (via /api/v1/chat nativo com fallback
automático para /v1/chat/completions) e cálculo preciso de TTFT, decode e tokens/s.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

import httpx


DEFAULT_API_URL = "http://localhost:1235/v1"
FALLBACK_API_URL = "http://localhost:1234/v1"


class _NativeChatFallbackError(Exception):
    """Sinaliza que o servidor/modelo não suporta POST /api/v1/chat ou o campo reasoning."""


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
    resposta_final: str = ""
    reasoning_content: str = ""
    model_used: str = ""
    endpoint_used: str = ""
    think_ignored_warning: bool = False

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
    """Extrai a origem base (sem /v1) para consultar endpoints estendidos como /api/v0/models e /api/v1/chat."""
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
        models_info=[],
        error="Nenhum servidor local encontrado nas portas 1235 (Bionic) ou 1234 (LM Studio).",
    )


def _finalize_metrics(
    *,
    t_start: float,
    t_first_token: Optional[float],
    t_last_token: Optional[float],
    chunks_with_text: int,
    reasoning_parts: list[str],
    content_parts: list[str],
    usage_info: Optional[dict[str, Any]],
    stats_info: Optional[dict[str, Any]],
    reported_model: str,
    endpoint_used: str,
    think_enabled: bool,
) -> InferenceMetrics:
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
        stats_info.get("total_output_tokens") is not None
        or stats_info.get("predicted_tokens_count") is not None
        or stats_info.get("tokens_per_second") is not None
    ):
        if stats_info.get("total_output_tokens") is not None:
            tokens_generated = int(stats_info["total_output_tokens"])
        elif stats_info.get("predicted_tokens_count") is not None:
            tokens_generated = int(stats_info["predicted_tokens_count"])

        if stats_info.get("input_tokens") is not None:
            prompt_tokens = int(stats_info["input_tokens"])
        elif stats_info.get("prompt_tokens_count") is not None:
            prompt_tokens = int(stats_info["prompt_tokens_count"])

        if stats_info.get("time_to_first_token_seconds") is not None and t_first_token is None:
            ttft_ms = float(stats_info["time_to_first_token_seconds"]) * 1000.0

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
        final_answer = raw_content.strip()
    else:
        full_response = raw_content
        # Caso o modelo emita tags <think>...</think> dentro de content, separa raciocínio e resposta final
        think_matches = re.findall(r"<think>(.*?)</think>", raw_content, flags=re.DOTALL)
        extracted_reasoning = "\n".join(m.strip() for m in think_matches if m.strip())
        if extracted_reasoning:
            final_answer = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL).strip()
        else:
            final_answer = raw_content.strip()

    think_ignored_warning = (not think_enabled) and bool(extracted_reasoning.strip())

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
        resposta_final=final_answer,
        reasoning_content=extracted_reasoning,
        model_used=reported_model,
        endpoint_used=endpoint_used,
        think_ignored_warning=think_ignored_warning,
    )


async def _stream_native_api_v1_chat(
    *,
    api_url: str,
    model_id: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    top_p: float,
    think_enabled: bool,
    on_token: Optional[Callable[[str, int, float], Awaitable[None]]],
    cancel_event: Optional[asyncio.Event],
) -> InferenceMetrics:
    """
    Tenta o endpoint nativo do LM Studio / Bionic (POST {origin}/api/v1/chat)
    com o parâmetro explícito `"reasoning": "off" | "on"` em streaming SSE.
    """
    origin = _api_origin(api_url)
    url = f"{origin}/api/v1/chat"

    payload: dict[str, Any] = {
        "model": model_id,
        "input": prompt,
        "temperature": 0.0,
        "max_output_tokens": max_tokens,
        "top_p": top_p,
        "reasoning": "on" if think_enabled else "off",
        "stream": True,
    }
    if system_prompt.strip():
        payload["system_prompt"] = system_prompt.strip()

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None

    chunks_with_text = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage_info: Optional[dict[str, Any]] = None
    stats_info: Optional[dict[str, Any]] = None
    reported_model = model_id
    current_event = ""

    timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code in (400, 404, 405, 422, 501):
                body = await response.aread()
                detail = body.decode("utf-8", errors="ignore")[:240]
                raise _NativeChatFallbackError(
                    f"HTTP {response.status_code} em {url}: {detail}"
                )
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
                    current_event = ""
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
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

                ev_type = str(chunk_json.get("type") or current_event or "").lower()

                if ev_type == "error" or "error" in chunk_json:
                    err_obj = chunk_json.get("error")
                    err_msg = (
                        err_obj.get("message", str(err_obj))
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                    if chunks_with_text == 0:
                        raise _NativeChatFallbackError(f"Erro em /api/v1/chat: {err_msg}")
                    raise RuntimeError(f"Erro durante streaming em {url}: {err_msg}")

                if chunk_json.get("model"):
                    reported_model = str(chunk_json["model"])
                if isinstance(chunk_json.get("usage"), dict):
                    usage_info = chunk_json["usage"]
                if isinstance(chunk_json.get("stats"), dict):
                    stats_info = chunk_json["stats"]

                reasoning_piece = ""
                content_piece = ""

                if ev_type == "reasoning.delta":
                    reasoning_piece = str(chunk_json.get("content") or "")
                elif ev_type == "message.delta":
                    content_piece = str(chunk_json.get("content") or "")
                elif ev_type == "chat.end":
                    result_obj = chunk_json.get("result") or {}
                    if isinstance(result_obj, dict):
                        if result_obj.get("model_instance_id"):
                            reported_model = str(result_obj["model_instance_id"])
                        if isinstance(result_obj.get("stats"), dict):
                            stats_info = result_obj["stats"]
                        # Se o servidor só enviou o output consolidado no chat.end
                        if not content_parts and not reasoning_parts:
                            for out_item in result_obj.get("output") or []:
                                if not isinstance(out_item, dict):
                                    continue
                                out_type = str(out_item.get("type", "")).lower()
                                out_text = str(out_item.get("content") or "")
                                if not out_text:
                                    continue
                                if out_type == "reasoning":
                                    reasoning_parts.append(out_text)
                                elif out_type == "message":
                                    content_parts.append(out_text)
                else:
                    # Compatibilidade caso um proxy retorne formato OpenAI em /api/v1/chat
                    choices = chunk_json.get("choices") or []
                    if choices and isinstance(choices[0], dict):
                        delta = choices[0].get("delta") or {}
                        reasoning_piece = str(delta.get("reasoning_content") or "")
                        content_piece = str(delta.get("content") or "")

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

    if chunks_with_text == 0 and not content_parts and not reasoning_parts:
        raise _NativeChatFallbackError("Nenhum conteúdo recebido de /api/v1/chat.")

    return _finalize_metrics(
        t_start=t_start,
        t_first_token=t_first_token,
        t_last_token=t_last_token,
        chunks_with_text=chunks_with_text,
        reasoning_parts=reasoning_parts,
        content_parts=content_parts,
        usage_info=usage_info,
        stats_info=stats_info,
        reported_model=reported_model,
        endpoint_used="/api/v1/chat",
        think_enabled=think_enabled,
    )


async def _stream_openai_chat_completions(
    *,
    api_url: str,
    model_id: str,
    prompt: str,
    system_prompt: str,
    max_tokens: int,
    seed: int,
    top_p: float,
    think_enabled: bool,
    include_think_kwargs: bool,
    on_token: Optional[Callable[[str, int, float], Awaitable[None]]],
    cancel_event: Optional[asyncio.Event],
) -> InferenceMetrics:
    """Executa POST /v1/chat/completions (fallback OpenAI-compatible)."""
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
    if include_think_kwargs:
        if not think_enabled:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["reasoning_effort"] = "none"
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": True}

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None

    chunks_with_text = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage_info: Optional[dict[str, Any]] = None
    stats_info: Optional[dict[str, Any]] = None
    reported_model = model_id

    timeout = httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0)

    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, json=payload) as response:
            if response.status_code in (400, 422) and include_think_kwargs:
                body = await response.aread()
                detail = body.decode("utf-8", errors="ignore")[:240]
                raise _NativeChatFallbackError(
                    f"Parâmetros extras rejeitados em {url} (HTTP {response.status_code}): {detail}"
                )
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
                if not line or not line.startswith("data:"):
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

                if isinstance(chunk_json.get("usage"), dict):
                    usage_info = chunk_json["usage"]
                if isinstance(chunk_json.get("stats"), dict):
                    stats_info = chunk_json["stats"]

                choices = chunk_json.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    reasoning_piece = str(delta.get("reasoning_content") or "")
                    content_piece = str(delta.get("content") or "")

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

    return _finalize_metrics(
        t_start=t_start,
        t_first_token=t_first_token,
        t_last_token=t_last_token,
        chunks_with_text=chunks_with_text,
        reasoning_parts=reasoning_parts,
        content_parts=content_parts,
        usage_info=usage_info,
        stats_info=stats_info,
        reported_model=reported_model,
        endpoint_used="/v1/chat/completions",
        think_enabled=think_enabled,
    )


def find_lms_binary() -> Optional[str]:
    """
    Localiza o executável oficial do CLI do LM Studio (`lms`):
    1. PATH do sistema
    2. Windows: %USERPROFILE%\\.lmstudio\\bin\\lms.exe e %USERPROFILE%\\.cache\\lm-studio\\bin\\lms.exe
    3. Linux/macOS: ~/.lmstudio/bin/lms e ~/.cache/lm-studio/bin/lms
    """
    in_path = shutil.which("lms")
    if in_path:
        return in_path

    home = Path.home()
    is_win = platform.system() == "Windows"
    candidates = (
        [
            home / ".lmstudio" / "bin" / "lms.exe",
            home / ".cache" / "lm-studio" / "bin" / "lms.exe",
        ]
        if is_win
        else [
            home / ".lmstudio" / "bin" / "lms",
            home / ".cache" / "lm-studio" / "bin" / "lms",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def _run_subprocess_sync(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    creationflags = 0
    if platform.system() == "Windows":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
        creationflags=creationflags,
    )


async def reload_model_hardware(
    model: str,
    gpu_mode: str = "gpu",
    context_length: Optional[str | int] = None,
) -> dict[str, Any]:
    """
    Descarrega o modelo atual (`lms unload --all`) e recarrega o modelo escolhido
    com `--gpu off` (Só CPU) ou `--gpu max` (GPU Ligada) e `--context-length` via CLI `lms`.
    Se `lms` não existir ou falhar, nunca lança exceção: retorna `auto_reload: False`
    com instruções manuais amigáveis.
    """
    mode_norm = "cpu" if (gpu_mode or "").strip().lower() in ("cpu", "off", "0") else "gpu"
    modo_hardware = "CPU" if mode_norm == "cpu" else "GPU"
    gpu_flag = "off" if mode_norm == "cpu" else "max"

    manual_instructions = (
        "No LM Studio / Bionic: 1) Ejete o modelo atual; 2) Ajuste 'GPU Offload' para 0 (desligado); "
        "3) Recarregue o modelo com o contexto desejado antes de iniciar a bateria."
        if mode_norm == "cpu"
        else "No LM Studio / Bionic: 1) Ejete o modelo atual; 2) Ajuste 'GPU Offload' para Max; "
        "3) Recarregue o modelo com o contexto desejado antes de iniciar a bateria."
    )

    model_clean = (model or "").strip()
    if not model_clean:
        return {
            "ok": False,
            "auto_reload": False,
            "lms_found": bool(find_lms_binary()),
            "gpu_mode": mode_norm,
            "modo_hardware": modo_hardware,
            "model": "",
            "message": "Nenhum modelo selecionado para recarregar.",
            "manual_instructions": manual_instructions,
        }

    lms_bin = find_lms_binary()
    if not lms_bin:
        return {
            "ok": False,
            "auto_reload": False,
            "lms_found": False,
            "gpu_mode": mode_norm,
            "modo_hardware": modo_hardware,
            "model": model_clean,
            "message": "CLI oficial 'lms' do LM Studio não foi encontrado no PATH nem em ~/.lmstudio/bin.",
            "manual_instructions": manual_instructions,
        }

    ctx_int: Optional[int] = None
    if context_length is not None and str(context_length).strip():
        try:
            parsed_ctx = int(str(context_length).strip())
            if parsed_ctx > 0:
                ctx_int = parsed_ctx
        except ValueError:
            ctx_int = None

    try:
        # 1. Descarrega modelos atualmente carregados
        unload_proc = await asyncio.to_thread(
            _run_subprocess_sync, [lms_bin, "unload", "--all"], 30.0
        )
        # Se o daemon do LM Studio estiver offline, o unload já acusará erro de conexão
        unload_err = (unload_proc.stderr or unload_proc.stdout or "").strip()

        # 2. Recarrega o modelo selecionado com offload exato (--gpu off | max) e contexto
        load_cmd = [lms_bin, "load", model_clean, "--gpu", gpu_flag, "-y"]
        if ctx_int is not None:
            load_cmd.extend(["--context-length", str(ctx_int)])

        load_proc = await asyncio.to_thread(_run_subprocess_sync, load_cmd, 180.0)
        load_out = (load_proc.stdout or "").strip()
        load_err = (load_proc.stderr or "").strip()

        if load_proc.returncode == 0:
            return {
                "ok": True,
                "auto_reload": True,
                "lms_found": True,
                "lms_path": lms_bin,
                "gpu_mode": mode_norm,
                "modo_hardware": modo_hardware,
                "model": model_clean,
                "context_length": ctx_int,
                "message": (
                    f"Modelo '{model_clean}' recarregado com sucesso em modo {modo_hardware} "
                    f"(--gpu {gpu_flag}"
                    + (f", contexto {ctx_int}" if ctx_int else "")
                    + ")."
                ),
                "details": load_out[-300:] if load_out else "",
            }

        err_summary = (load_err or load_out or unload_err or f"código {load_proc.returncode}")[:240]
        return {
            "ok": False,
            "auto_reload": False,
            "lms_found": True,
            "lms_path": lms_bin,
            "gpu_mode": mode_norm,
            "modo_hardware": modo_hardware,
            "model": model_clean,
            "context_length": ctx_int,
            "message": f"Falha ao recarregar via CLI lms ({err_summary}).",
            "manual_instructions": manual_instructions,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "auto_reload": False,
            "lms_found": True,
            "lms_path": lms_bin,
            "gpu_mode": mode_norm,
            "modo_hardware": modo_hardware,
            "model": model_clean,
            "message": "Tempo esgotado aguardando o CLI lms recarregar o modelo.",
            "manual_instructions": manual_instructions,
        }
    except Exception as exc:
        return {
            "ok": False,
            "auto_reload": False,
            "lms_found": True,
            "lms_path": lms_bin,
            "gpu_mode": mode_norm,
            "modo_hardware": modo_hardware,
            "model": model_clean,
            "message": f"Erro ao executar CLI lms: {exc}",
            "manual_instructions": manual_instructions,
        }


async def run_streaming_completion(
    api_url: str,
    model_id: str,
    prompt: str,
    system_prompt: str = "",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    seed: int = 42,
    top_p: float = 1.0,
    think_enabled: bool = False,
    on_token: Optional[Callable[[str, int, float], Awaitable[None]]] = None,
    cancel_event: Optional[asyncio.Event] = None,
) -> InferenceMetrics:
    """
    Executa inferência em streaming stateless com temperatura travada em 0.0.
    1. Tenta primeiro POST {host}/api/v1/chat com `"reasoning": "off" | "on"` (LM Studio / Bionic).
    2. Em caso de 404/erro de compatibilidade, cai automaticamente para POST /v1/chat/completions
       com `chat_template_kwargs: {"enable_thinking": false}` e `reasoning_effort: "none"`.
    3. Se o servidor rejeitar campos extras no /v1/chat/completions, retenta com payload OpenAI puro.
    """
    _ = temperature  # Temperatura sempre travada em 0.0

    try:
        try:
            return await _stream_native_api_v1_chat(
                api_url=api_url,
                model_id=model_id,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                top_p=top_p,
                think_enabled=think_enabled,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        except _NativeChatFallbackError:
            pass

        try:
            return await _stream_openai_chat_completions(
                api_url=api_url,
                model_id=model_id,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                seed=seed,
                top_p=top_p,
                think_enabled=think_enabled,
                include_think_kwargs=True,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        except _NativeChatFallbackError:
            return await _stream_openai_chat_completions(
                api_url=api_url,
                model_id=model_id,
                prompt=prompt,
                system_prompt=system_prompt,
                max_tokens=max_tokens,
                seed=seed,
                top_p=top_p,
                think_enabled=think_enabled,
                include_think_kwargs=False,
                on_token=on_token,
                cancel_event=cancel_event,
            )

    except httpx.ConnectError as exc:
        raise RuntimeError(
            f"Falha de conexão com {normalize_api_url(api_url)}. Verifique se o servidor do Bionic/LM Studio está rodando."
        ) from exc
    except httpx.ReadTimeout as exc:
        raise RuntimeError(
            "Timeout aguardando resposta do modelo. O modelo pode estar travado ou sobrecarregado."
        ) from exc
