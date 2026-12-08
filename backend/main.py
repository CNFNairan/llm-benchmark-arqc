"""
Servidor principal FastAPI do LLM Benchmark Studio (ARQC).

- Serve o frontend estático (100% offline) na raiz http://localhost:8000
- Transmite telemetria de hardware via WebSocket (/ws) em cadência configurável (300ms / 500ms / 1s)
- Orquestra a Bateria Padronizada (Baseline 2s + 1 Cold + 3 Warm) e Teste Rápido (1 execução)
- Suporta Modo Think (ativado/desativado), Conversa Curta vs. Conversa Longa,
  temperatura travada em 0.0, contexto padrão 8192 e max_tokens padrão 4096
- Exporta JSON completo (com respostas completas e raciocínio) e CSV estruturado
  (Cold apenas resumo/pico + Warm completo amostra por amostra + resumos + Média Warm)
"""

from __future__ import annotations

import asyncio
import csv
import io
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.lmstudio_client import (
    DEFAULT_API_URL,
    auto_detect_api,
    check_api_models,
    find_lms_binary,
    normalize_api_url,
    reload_model_hardware,
    run_streaming_completion,
)
from backend.prompts import (
    DEFAULT_PROMPT_CURTA,
    DEFAULT_PROMPT_LONGA,
    DEFAULT_SYSTEM_PROMPT,
)
from backend.telemetry import (
    SpilloverResult,
    TelemetryCollector,
    TelemetrySample,
    detect_spillover,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

DEFAULT_BENCHMARK_PROMPT = DEFAULT_PROMPT_CURTA
DEFAULT_CONTEXT_LENGTH = "8192"
DEFAULT_MAX_TOKENS = 4096
DEFAULT_QUANTIZATION = "4 bits (Q4_K_M)"
DEFAULT_MODO_THINK = "desativado"
DEFAULT_TIPO_CONVERSA = "curta"
DEFAULT_GPU_MODE = "gpu"
DEFAULT_MODO_HARDWARE = "GPU"
DEFAULT_SAMPLING_INTERVAL_MS = 300
ALLOWED_SAMPLING_INTERVALS_MS = (300, 500, 1000)

RUN_NAME_MAP = {
    "baseline": "Baseline",
    "cold": "Cold",
    "warm_1": "Warm 1",
    "warm_2": "Warm 2",
    "warm_3": "Warm 3",
    "quick": "Teste Rápido",
    "warm_avg": "Media Warm (2-4)",
}


def _normalize_sampling_ms(value: Optional[int]) -> int:
    if value in ALLOWED_SAMPLING_INTERVALS_MS:
        return int(value)
    return DEFAULT_SAMPLING_INTERVAL_MS


def _normalize_modo_think(value: Optional[str]) -> str:
    v = (value or "").strip().lower()
    if v in ("ativado", "ligado", "on", "true", "1"):
        return "ativado"
    return "desativado"


def _normalize_tipo_conversa(value: Optional[str]) -> str:
    v = (value or "").strip().lower()
    if v in ("longa", "long"):
        return "longa"
    return "curta"


def _normalize_gpu_mode(value: Optional[str]) -> tuple[str, str]:
    v = (value or "").strip().lower()
    if v in ("cpu", "off", "0", "so_cpu", "só cpu"):
        return "cpu", "CPU"
    return "gpu", "GPU"


def detect_gpu_activity_in_cpu_mode(
    modo_hardware: str,
    baseline_vram_gb: Optional[float],
    warm_runs: list[RunRecord],
) -> dict[str, Any]:
    """
    Proteção contra dados misturados no experimento I1:
    Quando o teste está marcado como Só CPU (`modo_hardware == "CPU"`), verifica as
    amostras das rodadas Warm para detectar uso ativo inesperado da GPU dedicada:
      - Uso da GPU > 30% por mais de 2 amostras consecutivas (>= 3 amostras seguidas), OU
      - Aumento significativo de VRAM dedicada (>= 0,5 GB acima do baseline).
    """
    if modo_hardware != "CPU":
        return {"warning": False, "message": "", "detail": ""}

    max_consecutive_over_30 = 0
    peak_gpu_pct = 0.0
    max_vram_delta_gb = 0.0

    for run in warm_runs:
        streak = 0
        for sample in run.warm_samples:
            gpu_pct = sample.get("gpu_pct")
            if gpu_pct is not None:
                g = float(gpu_pct)
                if g > peak_gpu_pct:
                    peak_gpu_pct = g
                if g > 30.0:
                    streak += 1
                    if streak > max_consecutive_over_30:
                        max_consecutive_over_30 = streak
                else:
                    streak = 0
            else:
                streak = 0

            vram_used = sample.get("vram_usada_gb")
            if baseline_vram_gb is not None and vram_used is not None:
                delta = float(vram_used) - float(baseline_vram_gb)
                if delta > max_vram_delta_gb:
                    max_vram_delta_gb = delta

    reasons: list[str] = []
    if max_consecutive_over_30 > 2:
        reasons.append(
            f"GPU acima de 30% por {max_consecutive_over_30} amostras consecutivas (pico {peak_gpu_pct:.1f}%)"
        )
    if max_vram_delta_gb >= 0.5:
        reasons.append(f"VRAM subiu +{max_vram_delta_gb:.2f} GB acima do baseline")

    if reasons:
        return {
            "warning": True,
            "message": (
                "Aviso: este teste foi marcado como Só CPU, mas a telemetria detectou uso ativo "
                "da GPU. Verifique se o GPU Offload está em 0 no LM Studio."
            ),
            "detail": " | ".join(reasons),
        }

    return {"warning": False, "message": "", "detail": ""}


class ModelReloadRequest(BaseModel):
    model: str
    gpu_mode: str = Field(default=DEFAULT_GPU_MODE)  # "gpu" | "cpu"
    context_length: Optional[str] = Field(default=DEFAULT_CONTEXT_LENGTH)


class BenchmarkConfig(BaseModel):
    api_url: str = Field(default=DEFAULT_API_URL)
    lhm_url: str = Field(default="http://localhost:8085/data.json")
    model: Optional[str] = None
    model_id: Optional[str] = None
    mode: str = Field(default="battery")  # "battery" (1 Cold + 3 Warm) ou "quick" (1 run)
    prompt: str = Field(default=DEFAULT_PROMPT_CURTA)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    temperature: float = Field(default=0.0)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=16, le=32768)
    seed: int = Field(default=42)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    pause_seconds: float = Field(default=3.0, ge=0.0, le=30.0)
    sampling_interval_ms: int = Field(default=DEFAULT_SAMPLING_INTERVAL_MS)
    modo_think: str = Field(default=DEFAULT_MODO_THINK)  # "ativado" | "desativado"
    tipo_conversa: str = Field(default=DEFAULT_TIPO_CONVERSA)  # "curta" | "longa"
    gpu_mode: str = Field(default=DEFAULT_GPU_MODE)  # "gpu" | "cpu"
    modo_hardware: Optional[str] = None  # "GPU" | "CPU"
    # Metadados do integrante / experimento
    member_name: str = Field(default="")
    quantization: str = Field(default=DEFAULT_QUANTIZATION)
    context_length: str = Field(default=DEFAULT_CONTEXT_LENGTH)
    notes: str = Field(default="")


class TelemetryConfigUpdate(BaseModel):
    lhm_url: Optional[str] = None
    sampling_interval_ms: Optional[int] = None


@dataclass
class RunRecord:
    phase: str  # "baseline", "cold", "warm_1", "warm_2", "warm_3", "quick"
    label: str
    timestamp_utc: str = ""
    ttft_ms: Optional[float] = None
    decode_time_s: Optional[float] = None
    total_time_s: Optional[float] = None
    tokens_generated: Optional[int] = None
    tokens_per_second: Optional[float] = None
    token_source: Optional[str] = None
    vram_peak_gb: Optional[float] = None
    vram_peak_percent: Optional[float] = None
    ram_peak_gb: Optional[float] = None
    ram_peak_percent: Optional[float] = None
    ram_delta_gb: Optional[float] = None
    gpu_max_percent: Optional[float] = None
    gpu_max_temp_c: Optional[float] = None
    cpu_max_percent: Optional[float] = None
    cpu_max_temp_c: Optional[float] = None
    gpu_shared_peak_gb: Optional[float] = None
    spillover: bool = False
    spillover_reason: str = "Sem spillover detectado"
    response_text: str = ""
    resposta_completa: str = ""
    resposta_final: str = ""
    reasoning_content: str = ""
    prompt_enviado: str = ""
    endpoint_used: str = ""
    think_ignored_warning: bool = False
    samples_count: int = 0
    warm_samples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConnectionManager:
    """Gerencia conexões WebSocket ativas para broadcast em tempo real."""

    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, message: dict[str, Any]) -> None:
        if not self.active:
            return
        dead: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.active.discard(ws)


def _format_warm_sample(
    run_nome: str,
    sample: TelemetrySample,
    elapsed_s: float,
    fase: str,
    tokens_acumulados: int,
    tokens_por_s_instantaneo: float,
    baseline_ram_gb: float,
) -> dict[str, Any]:
    spillover_inst = detect_spillover(baseline_ram_gb, [sample]).detected
    ts_iso = datetime.fromtimestamp(sample.timestamp, tz=timezone.utc).isoformat()
    return {
        "run_nome": run_nome,
        "timestamp": ts_iso,
        "tempo_decorrido_s": round(max(elapsed_s, 0.0), 2),
        "fase": fase,
        "cpu_pct": sample.cpu_percent,
        "ram_usada_gb": sample.ram_used_gb,
        "ram_total_gb": sample.ram_total_gb,
        "ram_pct": sample.ram_percent,
        "gpu_pct": sample.gpu_percent,
        "vram_usada_gb": sample.vram_used_gb,
        "vram_total_gb": sample.vram_total_gb,
        "gpu_compartilhada_gb": sample.gpu_shared_used_gb,
        "temp_gpu_c": sample.gpu_temp_c,
        "temp_cpu_c": sample.cpu_temp_c,
        "tokens_acumulados": tokens_acumulados,
        "tokens_por_s_instantaneo": round(tokens_por_s_instantaneo, 2),
        "spillover": spillover_inst,
    }


def build_report_csv(report: dict[str, Any]) -> str:
    """
    Constrói o CSV completo da bateria na ordem padronizada:
      1. Baseline (tipo_registro = "baseline")
      2. Cold (tipo_registro = "resumo_cold") — apenas 1 linha de resumo/pico
      3. Warm 1, Warm 2, Warm 3 — todas as amostras (tipo_registro = "amostra_warm")
         seguidas de 1 linha de resumo (tipo_registro = "resumo_warm") por rodada
      4. Media Warm (2-4) (tipo_registro = "media_warm")
    """
    meta = report.get("metadata") or {}
    params = report.get("parameters") or {}
    runs = report.get("runs") or []
    warm_avg = report.get("warm_average")

    headers = [
        "tipo_registro",
        "integrante",
        "so",
        "gpu",
        "modo_hardware",
        "modelo",
        "quantizacao",
        "contexto",
        "modo_think",
        "tipo_conversa",
        "temperatura",
        "run_nome",
        "timestamp",
        "tempo_decorrido_s",
        "fase",
        "ttft_ms",
        "decode_s",
        "tempo_total_s",
        "tokens_acumulados",
        "tokens_gerados",
        "tokens_por_s",
        "origem_tokens",
        "cpu_pct",
        "ram_usada_gb",
        "ram_total_gb",
        "ram_pct",
        "gpu_pct",
        "vram_usada_gb",
        "vram_total_gb",
        "gpu_compartilhada_gb",
        "temp_gpu_c",
        "temp_cpu_c",
        "spillover",
        "motivo_spillover",
        "resposta_completa",
        "reasoning_content",
        "prompt_enviado",
    ]

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(headers)

    def _v(val: Any) -> Any:
        return "" if val is None else val

    def _spill(flag: Any) -> str:
        return "Sim" if bool(flag) else "Não"

    member = meta.get("member_name", "")
    os_detail = meta.get("os_detail", "")
    gpu_name = meta.get("gpu_name", "")
    modo_hardware = meta.get("modo_hardware") or params.get("modo_hardware", DEFAULT_MODO_HARDWARE)
    model_id = meta.get("model_id", "")
    quant = meta.get("quantization", DEFAULT_QUANTIZATION)
    ctx = meta.get("context_length", DEFAULT_CONTEXT_LENGTH)
    modo_think = meta.get("modo_think") or params.get("modo_think", DEFAULT_MODO_THINK)
    tipo_conversa = meta.get("tipo_conversa") or params.get("tipo_conversa", DEFAULT_TIPO_CONVERSA)
    temp_val = params.get("temperature", 0.0)
    ram_total_meta = meta.get("ram_total_gb")
    vram_total_meta = meta.get("vram_total_gb")
    prompt_sent = meta.get("prompt_enviado") or params.get("prompt", "")

    for run in runs:
        phase = str(run.get("phase", ""))
        run_nome = RUN_NAME_MAP.get(phase, run.get("label") or phase)

        # 1. Baseline
        if phase == "baseline":
            writer.writerow(
                [
                    "baseline",
                    member,
                    os_detail,
                    gpu_name,
                    modo_hardware,
                    model_id,
                    quant,
                    ctx,
                    modo_think,
                    tipo_conversa,
                    temp_val,
                    "Baseline",
                    run.get("timestamp_utc") or report.get("timestamp_utc", ""),
                    "",
                    "baseline",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    _v(run.get("cpu_max_percent")),
                    _v(run.get("ram_peak_gb")),
                    _v(ram_total_meta),
                    _v(run.get("ram_peak_percent")),
                    _v(run.get("gpu_max_percent")),
                    _v(run.get("vram_peak_gb")),
                    _v(vram_total_meta),
                    _v(run.get("gpu_shared_peak_gb")),
                    _v(run.get("gpu_max_temp_c")),
                    _v(run.get("cpu_max_temp_c")),
                    "Não",
                    run.get("spillover_reason", "Referência em repouso"),
                    "",
                    "",
                    prompt_sent,
                ]
            )
            continue

        # 2. Cold (Run 1) — SOMENTE 1 linha de resumo/pico (sem série temporal)
        if phase == "cold":
            writer.writerow(
                [
                    "resumo_cold",
                    member,
                    os_detail,
                    gpu_name,
                    modo_hardware,
                    model_id,
                    quant,
                    ctx,
                    modo_think,
                    tipo_conversa,
                    temp_val,
                    "Cold",
                    run.get("timestamp_utc", ""),
                    "",
                    "resumo",
                    _v(run.get("ttft_ms")),
                    _v(run.get("decode_time_s")),
                    _v(run.get("total_time_s")),
                    "",
                    _v(run.get("tokens_generated")),
                    _v(run.get("tokens_per_second")),
                    _v(run.get("token_source")),
                    _v(run.get("cpu_max_percent")),
                    _v(run.get("ram_peak_gb")),
                    _v(ram_total_meta),
                    _v(run.get("ram_peak_percent")),
                    _v(run.get("gpu_max_percent")),
                    _v(run.get("vram_peak_gb")),
                    _v(vram_total_meta),
                    _v(run.get("gpu_shared_peak_gb")),
                    _v(run.get("gpu_max_temp_c")),
                    _v(run.get("cpu_max_temp_c")),
                    _spill(run.get("spillover")),
                    run.get("spillover_reason", ""),
                    run.get("resposta_completa") or run.get("response_text", ""),
                    run.get("reasoning_content", ""),
                    run.get("prompt_enviado") or prompt_sent,
                ]
            )
            continue

        # 3. Rodadas Warm (Warm 1, Warm 2, Warm 3): todas as amostras + 1 linha de resumo
        if phase.startswith("warm_"):
            for sample in run.get("warm_samples") or []:
                writer.writerow(
                    [
                        "amostra_warm",
                        member,
                        os_detail,
                        gpu_name,
                        modo_hardware,
                        model_id,
                        quant,
                        ctx,
                        modo_think,
                        tipo_conversa,
                        temp_val,
                        sample.get("run_nome") or run_nome,
                        sample.get("timestamp", ""),
                        f"{float(sample.get('tempo_decorrido_s', 0.0)):.2f}",
                        sample.get("fase", ""),
                        "",
                        "",
                        "",
                        _v(sample.get("tokens_acumulados")),
                        "",
                        _v(sample.get("tokens_por_s_instantaneo")),
                        "",
                        _v(sample.get("cpu_pct")),
                        _v(sample.get("ram_usada_gb")),
                        _v(sample.get("ram_total_gb")),
                        _v(sample.get("ram_pct")),
                        _v(sample.get("gpu_pct")),
                        _v(sample.get("vram_usada_gb")),
                        _v(sample.get("vram_total_gb")),
                        _v(sample.get("gpu_compartilhada_gb")),
                        _v(sample.get("temp_gpu_c")),
                        _v(sample.get("temp_cpu_c")),
                        _spill(sample.get("spillover")),
                        "",
                        "",
                        "",
                        "",
                    ]
                )

            writer.writerow(
                [
                    "resumo_warm",
                    member,
                    os_detail,
                    gpu_name,
                    modo_hardware,
                    model_id,
                    quant,
                    ctx,
                    modo_think,
                    tipo_conversa,
                    temp_val,
                    run_nome,
                    run.get("timestamp_utc", ""),
                    "",
                    "resumo",
                    _v(run.get("ttft_ms")),
                    _v(run.get("decode_time_s")),
                    _v(run.get("total_time_s")),
                    "",
                    _v(run.get("tokens_generated")),
                    _v(run.get("tokens_per_second")),
                    _v(run.get("token_source")),
                    _v(run.get("cpu_max_percent")),
                    _v(run.get("ram_peak_gb")),
                    _v(ram_total_meta),
                    _v(run.get("ram_peak_percent")),
                    _v(run.get("gpu_max_percent")),
                    _v(run.get("vram_peak_gb")),
                    _v(vram_total_meta),
                    _v(run.get("gpu_shared_peak_gb")),
                    _v(run.get("gpu_max_temp_c")),
                    _v(run.get("cpu_max_temp_c")),
                    _spill(run.get("spillover")),
                    run.get("spillover_reason", ""),
                    run.get("resposta_completa") or run.get("response_text", ""),
                    run.get("reasoning_content", ""),
                    run.get("prompt_enviado") or prompt_sent,
                ]
            )
            continue

        # Teste Rápido (1 execução)
        writer.writerow(
            [
                "resumo_quick",
                member,
                os_detail,
                gpu_name,
                modo_hardware,
                model_id,
                quant,
                ctx,
                modo_think,
                tipo_conversa,
                temp_val,
                run_nome,
                run.get("timestamp_utc", ""),
                "",
                "resumo",
                _v(run.get("ttft_ms")),
                _v(run.get("decode_time_s")),
                _v(run.get("total_time_s")),
                "",
                _v(run.get("tokens_generated")),
                _v(run.get("tokens_per_second")),
                _v(run.get("token_source")),
                _v(run.get("cpu_max_percent")),
                _v(run.get("ram_peak_gb")),
                _v(ram_total_meta),
                _v(run.get("ram_peak_percent")),
                _v(run.get("gpu_max_percent")),
                _v(run.get("vram_peak_gb")),
                _v(vram_total_meta),
                _v(run.get("gpu_shared_peak_gb")),
                _v(run.get("gpu_max_temp_c")),
                _v(run.get("cpu_max_temp_c")),
                _spill(run.get("spillover")),
                run.get("spillover_reason", ""),
                run.get("resposta_completa") or run.get("response_text", ""),
                run.get("reasoning_content", ""),
                run.get("prompt_enviado") or prompt_sent,
            ]
        )

    # 4. Média Warm (2-4)
    if warm_avg:
        writer.writerow(
            [
                "media_warm",
                member,
                os_detail,
                gpu_name,
                modo_hardware,
                model_id,
                quant,
                ctx,
                modo_think,
                tipo_conversa,
                temp_val,
                "Media Warm (2-4)",
                report.get("finished_at_utc", ""),
                "",
                "media",
                _v(warm_avg.get("ttft_ms")),
                _v(warm_avg.get("decode_time_s")),
                _v(warm_avg.get("total_time_s")),
                "",
                _v(warm_avg.get("tokens_generated")),
                _v(warm_avg.get("tokens_per_second")),
                _v(warm_avg.get("token_source")),
                _v(warm_avg.get("cpu_max_percent")),
                _v(warm_avg.get("ram_peak_gb")),
                _v(ram_total_meta),
                _v(warm_avg.get("ram_peak_percent")),
                _v(warm_avg.get("gpu_max_percent")),
                _v(warm_avg.get("vram_peak_gb")),
                _v(vram_total_meta),
                _v(warm_avg.get("gpu_shared_peak_gb")),
                _v(warm_avg.get("gpu_max_temp_c")),
                _v(warm_avg.get("cpu_max_temp_c")),
                _spill(warm_avg.get("spillover")),
                warm_avg.get("spillover_reason", ""),
                "",
                "",
                "",
            ]
        )

    return output.getvalue()


class BenchmarkOrchestrator:
    """Mantém estado global da telemetria, sessões de benchmark e cancelamento."""

    def __init__(self) -> None:
        self.collector = TelemetryCollector()
        self.ws_manager = ConnectionManager()
        self.latest_telemetry: Optional[TelemetrySample] = None
        self.telemetry_task: Optional[asyncio.Task[Any]] = None
        self.sampling_interval_ms: int = DEFAULT_SAMPLING_INTERVAL_MS

        self.is_running: bool = False
        self.current_task: Optional[asyncio.Task[Any]] = None
        self.cancel_event = asyncio.Event()
        self.active_run_samples: Optional[list[TelemetrySample]] = None
        self.active_warm_tracker: Optional[dict[str, Any]] = None
        self.session_timeseries: list[dict[str, Any]] = []
        self.last_report: Optional[dict[str, Any]] = None

    def set_sampling_interval_ms(self, interval_ms: int) -> int:
        self.sampling_interval_ms = _normalize_sampling_ms(interval_ms)
        return self.sampling_interval_ms

    def _record_warm_tick(self, sample: TelemetrySample) -> None:
        tracker = self.active_warm_tracker
        if tracker is None:
            return
        now = time.perf_counter()
        elapsed_s = max(now - tracker["t_start"], 0.0)
        t_first = tracker["t_first_token"]
        tokens_acc = int(tracker["chunks_received"])

        if t_first is None:
            fase = "prefill"
            tps_inst = 0.0
        else:
            fase = "decode"
            decode_elapsed = max(now - t_first, 0.0)
            if decode_elapsed >= 0.05:
                tps_inst = tokens_acc / decode_elapsed
            else:
                tps_inst = tokens_acc / max(elapsed_s, 0.05) if tokens_acc > 0 else 0.0

        tracker["samples"].append(
            _format_warm_sample(
                run_nome=tracker["run_nome"],
                sample=sample,
                elapsed_s=elapsed_s,
                fase=fase,
                tokens_acumulados=tokens_acc,
                tokens_por_s_instantaneo=tps_inst,
                baseline_ram_gb=tracker["baseline_ram_gb"],
            )
        )

    async def start_telemetry_loop(self) -> None:
        async def _loop() -> None:
            while True:
                try:
                    sample = await self.collector.collect()
                    self.latest_telemetry = sample
                    if self.active_run_samples is not None:
                        self.active_run_samples.append(sample)
                    if self.active_warm_tracker is not None:
                        self._record_warm_tick(sample)
                    if self.is_running:
                        self.session_timeseries.append(sample.to_dict())
                    await self.ws_manager.broadcast(
                        {"type": "telemetry", "data": sample.to_dict()}
                    )
                except asyncio.CancelledError:
                    break
                except Exception:
                    pass
                await asyncio.sleep(self.sampling_interval_ms / 1000.0)

        self.telemetry_task = asyncio.create_task(_loop())

    async def stop_telemetry_loop(self) -> None:
        if self.telemetry_task:
            self.telemetry_task.cancel()
            try:
                await self.telemetry_task
            except asyncio.CancelledError:
                pass
        await self.collector.close()

    def _summarize_samples(
        self,
        samples: list[TelemetrySample],
        baseline_ram_gb: float,
    ) -> tuple[dict[str, Optional[float]], SpilloverResult]:
        if not samples:
            return (
                {
                    "vram_peak_gb": None,
                    "vram_peak_percent": None,
                    "ram_peak_gb": None,
                    "ram_peak_percent": None,
                    "gpu_max_percent": None,
                    "gpu_max_temp_c": None,
                    "cpu_max_percent": None,
                    "cpu_max_temp_c": None,
                    "gpu_shared_peak_gb": None,
                },
                SpilloverResult(),
            )

        def _max_opt(vals: list[Optional[float]]) -> Optional[float]:
            clean = [v for v in vals if v is not None]
            return round(max(clean), 3) if clean else None

        stats = {
            "vram_peak_gb": _max_opt([s.vram_used_gb for s in samples]),
            "vram_peak_percent": _max_opt([s.vram_percent for s in samples]),
            "ram_peak_gb": round(max(s.ram_used_gb for s in samples), 3),
            "ram_peak_percent": round(max(s.ram_percent for s in samples), 1),
            "gpu_max_percent": _max_opt([s.gpu_percent for s in samples]),
            "gpu_max_temp_c": _max_opt([s.gpu_temp_c for s in samples]),
            "cpu_max_percent": round(max(s.cpu_percent for s in samples), 1),
            "cpu_max_temp_c": _max_opt([s.cpu_temp_c for s in samples]),
            "gpu_shared_peak_gb": _max_opt([s.gpu_shared_used_gb for s in samples]),
        }
        spillover = detect_spillover(baseline_ram_gb, samples)
        return stats, spillover

    def _compute_warm_average(self, warm_runs: list[RunRecord]) -> Optional[dict[str, Any]]:
        if not warm_runs:
            return None

        def _avg(values: list[Optional[float]], digits: int = 2) -> Optional[float]:
            clean = [v for v in values if v is not None]
            if not clean:
                return None
            return round(sum(clean) / len(clean), digits)

        any_spillover = any(r.spillover for r in warm_runs)
        spillover_reasons = [r.spillover_reason for r in warm_runs if r.spillover]

        return {
            "phase": "warm_avg",
            "label": "MÉDIA WARM (2–4)",
            "tokens_per_second": _avg([r.tokens_per_second for r in warm_runs], 2),
            "ttft_ms": _avg([r.ttft_ms for r in warm_runs], 1),
            "decode_time_s": _avg([r.decode_time_s for r in warm_runs], 3),
            "total_time_s": _avg([r.total_time_s for r in warm_runs], 3),
            "tokens_generated": _avg(
                [float(r.tokens_generated) if r.tokens_generated is not None else None for r in warm_runs],
                1,
            ),
            "token_source": warm_runs[0].token_source,
            "vram_peak_gb": _avg([r.vram_peak_gb for r in warm_runs], 3),
            "vram_peak_percent": _avg([r.vram_peak_percent for r in warm_runs], 1),
            "ram_peak_gb": _avg([r.ram_peak_gb for r in warm_runs], 3),
            "ram_peak_percent": _avg([r.ram_peak_percent for r in warm_runs], 1),
            "ram_delta_gb": _avg([r.ram_delta_gb for r in warm_runs], 3),
            "gpu_max_percent": _avg([r.gpu_max_percent for r in warm_runs], 1),
            "gpu_max_temp_c": _avg([r.gpu_max_temp_c for r in warm_runs], 1),
            "cpu_max_percent": _avg([r.cpu_max_percent for r in warm_runs], 1),
            "cpu_max_temp_c": _avg([r.cpu_max_temp_c for r in warm_runs], 1),
            "gpu_shared_peak_gb": _avg([r.gpu_shared_peak_gb for r in warm_runs], 3),
            "spillover": any_spillover,
            "spillover_reason": " | ".join(dict.fromkeys(spillover_reasons))
            if spillover_reasons
            else "Sem spillover detectado",
        }

    async def start_benchmark(self, config: BenchmarkConfig) -> dict[str, Any]:
        if self.is_running:
            raise HTTPException(status_code=409, detail="Já existe uma execução em andamento.")

        self.collector.set_lhm_url(config.lhm_url)
        self.set_sampling_interval_ms(config.sampling_interval_ms)
        # Temperatura sempre travada em 0.0; normaliza modo_think, tipo_conversa e gpu_mode/modo_hardware
        config.temperature = 0.0
        config.modo_think = _normalize_modo_think(config.modo_think)
        config.tipo_conversa = _normalize_tipo_conversa(config.tipo_conversa)
        gpu_mode_norm, modo_hardware_norm = _normalize_gpu_mode(
            config.gpu_mode if config.gpu_mode else config.modo_hardware
        )
        config.gpu_mode = gpu_mode_norm
        config.modo_hardware = modo_hardware_norm

        api_url = normalize_api_url(config.api_url)
        status = await check_api_models(api_url)
        if not status.connected:
            raise HTTPException(status_code=503, detail=status.error or "API local desconectada.")
        requested_model = (config.model or config.model_id or "").strip() or None
        if not status.model_id and not requested_model:
            raise HTTPException(
                status_code=400,
                detail="Nenhum modelo selecionado ou disponível no Bionic / LM Studio.",
            )

        selected_model = requested_model or status.model_id or ""
        self.cancel_event.clear()
        self.is_running = True
        self.session_timeseries = []

        self.current_task = asyncio.create_task(
            self._execute_protocol(config, api_url, selected_model)
        )
        return {
            "status": "started",
            "model": selected_model,
            "mode": config.mode,
            "modo_think": config.modo_think,
            "tipo_conversa": config.tipo_conversa,
            "gpu_mode": config.gpu_mode,
            "modo_hardware": config.modo_hardware,
        }

    async def abort_benchmark(self) -> dict[str, Any]:
        if not self.is_running:
            return {"status": "idle"}
        self.cancel_event.set()
        if self.current_task and not self.current_task.done():
            self.current_task.cancel()
        return {"status": "aborting"}

    async def _sleep_interruptible(self, seconds: float, status_prefix: str) -> None:
        remaining = seconds
        while remaining > 0:
            if self.cancel_event.is_set():
                raise asyncio.CancelledError("Abortado durante pausa.")
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_progress",
                    "phase": "pause",
                    "message": f"{status_prefix} ({remaining:.1f}s)...",
                }
            )
            step = min(0.5, remaining)
            await asyncio.sleep(step)
            remaining -= step

    async def _execute_protocol(
        self,
        config: BenchmarkConfig,
        api_url: str,
        model_id: str,
    ) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        runs: list[RunRecord] = []
        think_enabled = config.modo_think == "ativado"

        if config.mode == "quick":
            plan = [("quick", "Teste Rápido (1/1)")]
        else:
            plan = [
                ("cold", "Run 1 (Cold)"),
                ("warm_1", "Run 2 (Warm 1)"),
                ("warm_2", "Run 3 (Warm 2)"),
                ("warm_3", "Run 4 (Warm 3)"),
            ]

        total_steps = len(plan)

        try:
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_started",
                    "mode": config.mode,
                    "model": model_id,
                    "modo_think": config.modo_think,
                    "tipo_conversa": config.tipo_conversa,
                    "total_runs": total_steps,
                }
            )

            # 1. Captura Baseline (2 segundos em repouso)
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_progress",
                    "phase": "baseline",
                    "step": 0,
                    "total_steps": total_steps,
                    "message": "Capturando Baseline em repouso (2,0s)...",
                }
            )
            baseline_samples: list[TelemetrySample] = []
            self.active_run_samples = baseline_samples
            await asyncio.sleep(2.0)
            self.active_run_samples = None

            if self.cancel_event.is_set():
                raise asyncio.CancelledError("Abortado durante baseline.")

            if not baseline_samples and self.latest_telemetry is not None:
                baseline_samples.append(self.latest_telemetry)

            def _avg_samples(vals: list[Optional[float]], digits: int = 3) -> Optional[float]:
                clean = [v for v in vals if v is not None]
                return round(sum(clean) / len(clean), digits) if clean else None

            baseline_ram_gb = (
                round(sum(s.ram_used_gb for s in baseline_samples) / len(baseline_samples), 3)
                if baseline_samples
                else 0.0
            )
            baseline_record = RunRecord(
                phase="baseline",
                label="Baseline (Repouso)",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                vram_peak_gb=_avg_samples([s.vram_used_gb for s in baseline_samples], 3),
                vram_peak_percent=_avg_samples([s.vram_percent for s in baseline_samples], 1),
                ram_peak_gb=baseline_ram_gb,
                ram_peak_percent=_avg_samples([s.ram_percent for s in baseline_samples], 1),
                ram_delta_gb=0.0,
                gpu_max_percent=_avg_samples([s.gpu_percent for s in baseline_samples], 1),
                gpu_max_temp_c=_avg_samples([s.gpu_temp_c for s in baseline_samples], 1),
                cpu_max_percent=_avg_samples([s.cpu_percent for s in baseline_samples], 1),
                cpu_max_temp_c=_avg_samples([s.cpu_temp_c for s in baseline_samples], 1),
                gpu_shared_peak_gb=_avg_samples([s.gpu_shared_used_gb for s in baseline_samples], 3),
                spillover=False,
                spillover_reason="Referência em repouso",
                samples_count=len(baseline_samples),
            )
            runs.append(baseline_record)
            await self.ws_manager.broadcast(
                {"type": "run_completed", "run": baseline_record.to_dict()}
            )

            # 2. Execução das rodadas (Cold + 3 Warm, ou Quick)
            for idx, (phase_key, phase_label) in enumerate(plan, start=1):
                if self.cancel_event.is_set():
                    raise asyncio.CancelledError("Abortado pelo usuário.")

                await self.ws_manager.broadcast(
                    {
                        "type": "benchmark_progress",
                        "phase": phase_key,
                        "step": idx,
                        "total_steps": total_steps,
                        "message": f"{phase_label} ({idx}/{total_steps}) — Aguardando modelo carregar e iniciar geração...",
                        "waiting_first_token": True,
                        "clear_stream": True,
                    }
                )

                run_samples: list[TelemetrySample] = []
                initial_sample = self.latest_telemetry or await self.collector.collect()
                run_samples.append(initial_sample)
                self.active_run_samples = run_samples

                is_warm_run = phase_key.startswith("warm_")
                warm_run_samples: list[dict[str, Any]] = []
                run_nome = RUN_NAME_MAP.get(phase_key, phase_label)
                t_run_start = time.perf_counter()

                if is_warm_run:
                    warm_run_samples.append(
                        _format_warm_sample(
                            run_nome=run_nome,
                            sample=initial_sample,
                            elapsed_s=0.0,
                            fase="prefill",
                            tokens_acumulados=0,
                            tokens_por_s_instantaneo=0.0,
                            baseline_ram_gb=baseline_ram_gb,
                        )
                    )
                    self.active_warm_tracker = {
                        "run_nome": run_nome,
                        "t_start": t_run_start,
                        "t_first_token": None,
                        "chunks_received": 0,
                        "baseline_ram_gb": baseline_ram_gb,
                        "samples": warm_run_samples,
                    }
                else:
                    self.active_warm_tracker = None

                async def _on_token(text_piece: str, chunk_count: int, elapsed: float) -> None:
                    if self.active_warm_tracker is not None:
                        if self.active_warm_tracker["t_first_token"] is None:
                            self.active_warm_tracker["t_first_token"] = time.perf_counter()
                        self.active_warm_tracker["chunks_received"] = chunk_count
                    await self.ws_manager.broadcast(
                        {
                            "type": "token_chunk",
                            "phase": phase_key,
                            "label": phase_label,
                            "text": text_piece,
                            "chunks": chunk_count,
                            "elapsed_s": round(elapsed, 2),
                        }
                    )

                metrics = await run_streaming_completion(
                    api_url=api_url,
                    model_id=model_id,
                    prompt=config.prompt,
                    system_prompt=config.system_prompt,
                    temperature=0.0,
                    max_tokens=config.max_tokens,
                    seed=config.seed,
                    top_p=config.top_p,
                    think_enabled=think_enabled,
                    on_token=_on_token,
                    cancel_event=self.cancel_event,
                )

                self.active_warm_tracker = None
                self.active_run_samples = None

                if is_warm_run:
                    final_sample = self.latest_telemetry or initial_sample
                    final_elapsed = round(metrics.total_time_s, 2)
                    final_phase = "decode" if metrics.chunks_received > 0 else "prefill"
                    last_recorded = warm_run_samples[-1] if warm_run_samples else None
                    if (
                        last_recorded is None
                        or last_recorded["tempo_decorrido_s"] != final_elapsed
                        or last_recorded["tokens_acumulados"] != metrics.tokens_generated
                    ):
                        warm_run_samples.append(
                            _format_warm_sample(
                                run_nome=run_nome,
                                sample=final_sample,
                                elapsed_s=final_elapsed,
                                fase=final_phase,
                                tokens_acumulados=metrics.tokens_generated,
                                tokens_por_s_instantaneo=metrics.tokens_per_second
                                if final_phase == "decode"
                                else 0.0,
                                baseline_ram_gb=baseline_ram_gb,
                            )
                        )

                hw_stats, spillover = self._summarize_samples(run_samples, baseline_ram_gb)

                record = RunRecord(
                    phase=phase_key,
                    label=phase_label,
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    ttft_ms=metrics.ttft_ms,
                    decode_time_s=metrics.decode_time_s,
                    total_time_s=metrics.total_time_s,
                    tokens_generated=metrics.tokens_generated,
                    tokens_per_second=metrics.tokens_per_second,
                    token_source=metrics.token_source,
                    vram_peak_gb=hw_stats["vram_peak_gb"],
                    vram_peak_percent=hw_stats["vram_peak_percent"],
                    ram_peak_gb=hw_stats["ram_peak_gb"],
                    ram_peak_percent=hw_stats["ram_peak_percent"],
                    ram_delta_gb=spillover.ram_delta_gb,
                    gpu_max_percent=hw_stats["gpu_max_percent"],
                    gpu_max_temp_c=hw_stats["gpu_max_temp_c"],
                    cpu_max_percent=hw_stats["cpu_max_percent"],
                    cpu_max_temp_c=hw_stats["cpu_max_temp_c"],
                    gpu_shared_peak_gb=hw_stats["gpu_shared_peak_gb"],
                    spillover=spillover.detected,
                    spillover_reason=spillover.reason,
                    response_text=metrics.resposta_completa,
                    resposta_completa=metrics.resposta_completa,
                    resposta_final=metrics.resposta_final,
                    reasoning_content=metrics.reasoning_content,
                    prompt_enviado=config.prompt,
                    endpoint_used=metrics.endpoint_used,
                    think_ignored_warning=metrics.think_ignored_warning,
                    samples_count=len(warm_run_samples) if is_warm_run else len(run_samples),
                    warm_samples=warm_run_samples if is_warm_run else [],
                )
                runs.append(record)

                run_ws_payload = record.to_dict()
                run_ws_payload.pop("warm_samples", None)
                await self.ws_manager.broadcast(
                    {"type": "run_completed", "run": run_ws_payload}
                )

                # Pausa configurável entre rodadas
                if idx < total_steps and config.pause_seconds > 0:
                    await self._sleep_interruptible(
                        config.pause_seconds,
                        f"Pausa de estabilização antes da rodada {idx + 1}/{total_steps}",
                    )

            warm_runs = [r for r in runs if r.phase.startswith("warm_")]
            warm_avg = self._compute_warm_average(warm_runs)
            any_think_ignored = any(r.think_ignored_warning for r in runs)
            modo_hardware = config.modo_hardware or DEFAULT_MODO_HARDWARE
            cpu_gpu_check = detect_gpu_activity_in_cpu_mode(
                modo_hardware=modo_hardware,
                baseline_vram_gb=baseline_record.vram_peak_gb,
                warm_runs=warm_runs,
            )

            latest = self.latest_telemetry
            report = {
                "timestamp_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "mode": config.mode,
                "prompt_enviado": config.prompt,
                "metadata": {
                    "member_name": config.member_name,
                    "model_id": model_id,
                    "quantization": config.quantization or DEFAULT_QUANTIZATION,
                    "context_length": config.context_length or DEFAULT_CONTEXT_LENGTH,
                    "modo_think": config.modo_think,
                    "tipo_conversa": config.tipo_conversa,
                    "gpu_mode": config.gpu_mode,
                    "modo_hardware": modo_hardware,
                    "think_ignored_warning": any_think_ignored,
                    "cpu_mode_gpu_warning": cpu_gpu_check["warning"],
                    "cpu_mode_gpu_warning_message": cpu_gpu_check["message"],
                    "cpu_mode_gpu_warning_detail": cpu_gpu_check["detail"],
                    "notes": config.notes,
                    "prompt_enviado": config.prompt,
                    "api_url": api_url,
                    "os_detail": latest.os_detail if latest else self.collector.os_detail,
                    "gpu_name": latest.gpu_name if latest else "Não detectada",
                    "telemetry_source": latest.telemetry_source if latest else "Desconhecida",
                    "ram_total_gb": latest.ram_total_gb if latest else None,
                    "vram_total_gb": latest.vram_total_gb if latest else None,
                },
                "parameters": {
                    "temperature": 0.0,
                    "max_tokens": config.max_tokens,
                    "seed": config.seed,
                    "top_p": config.top_p,
                    "pause_seconds": config.pause_seconds,
                    "sampling_interval_ms": self.sampling_interval_ms,
                    "modo_think": config.modo_think,
                    "tipo_conversa": config.tipo_conversa,
                    "gpu_mode": config.gpu_mode,
                    "modo_hardware": modo_hardware,
                    "system_prompt": config.system_prompt,
                    "prompt": config.prompt,
                },
                "runs": [r.to_dict() for r in runs],
                "warm_average": warm_avg,
                "telemetry_timeseries": self.session_timeseries,
            }
            self.last_report = report

            ws_report = {k: v for k, v in report.items() if k != "telemetry_timeseries"}
            ws_report["runs"] = [
                {rk: rv for rk, rv in r.items() if rk != "warm_samples"}
                for r in ws_report["runs"]
            ]
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_completed",
                    "report": ws_report,
                }
            )

        except asyncio.CancelledError:
            self.active_warm_tracker = None
            self.active_run_samples = None
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_aborted",
                    "message": "Execução abortada pelo usuário.",
                }
            )
        except Exception as exc:
            self.active_warm_tracker = None
            self.active_run_samples = None
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_error",
                    "message": str(exc),
                }
            )
        finally:
            self.active_warm_tracker = None
            self.active_run_samples = None
            self.is_running = False
            self.current_task = None


orchestrator = BenchmarkOrchestrator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await orchestrator.start_telemetry_loop()
    try:
        yield
    finally:
        if orchestrator.is_running:
            await orchestrator.abort_benchmark()
        await orchestrator.stop_telemetry_loop()


app = FastAPI(
    title="LLM Benchmark Studio — ARQC",
    version="1.2.0",
    lifespan=lifespan,
)


@app.get("/api/defaults")
async def get_defaults() -> dict[str, Any]:
    return {
        "api_url": DEFAULT_API_URL,
        "lhm_url": orchestrator.collector.lhm_url,
        "prompt": DEFAULT_PROMPT_CURTA,
        "prompt_curta": DEFAULT_PROMPT_CURTA,
        "prompt_longa": DEFAULT_PROMPT_LONGA,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "temperature": 0.0,
        "max_tokens": DEFAULT_MAX_TOKENS,
        "seed": 42,
        "top_p": 1.0,
        "pause_seconds": 3.0,
        "context_length": DEFAULT_CONTEXT_LENGTH,
        "quantization": DEFAULT_QUANTIZATION,
        "modo_think": DEFAULT_MODO_THINK,
        "tipo_conversa": DEFAULT_TIPO_CONVERSA,
        "gpu_mode": DEFAULT_GPU_MODE,
        "modo_hardware": DEFAULT_MODO_HARDWARE,
        "lms_found": bool(find_lms_binary()),
        "sampling_interval_ms": orchestrator.sampling_interval_ms,
        "os_detail": orchestrator.collector.os_detail,
    }


@app.post("/api/model/reload-hardware")
async def api_reload_model_hardware(body: ModelReloadRequest) -> dict[str, Any]:
    if orchestrator.is_running:
        raise HTTPException(
            status_code=409,
            detail="Não é possível recarregar o modelo enquanto uma bateria está em andamento.",
        )

    gpu_mode_norm, modo_hw_norm = _normalize_gpu_mode(body.gpu_mode)
    await orchestrator.ws_manager.broadcast(
        {
            "type": "model_reload_status",
            "status": "loading",
            "gpu_mode": gpu_mode_norm,
            "modo_hardware": modo_hw_norm,
            "model": body.model,
            "message": f"Descarregando modelo atual e recarregando '{body.model}' em modo {modo_hw_norm}...",
        }
    )

    result = await reload_model_hardware(
        model=body.model,
        gpu_mode=gpu_mode_norm,
        context_length=body.context_length,
    )

    await orchestrator.ws_manager.broadcast(
        {
            "type": "model_reload_status",
            "status": "done" if result.get("ok") else "manual_required",
            **result,
        }
    )
    return result


@app.get("/api/models")
async def get_models(api_url: str = DEFAULT_API_URL) -> dict[str, Any]:
    status = await check_api_models(api_url)
    return status.to_dict()


@app.get("/api/llm/status")
async def get_llm_status(api_url: str = DEFAULT_API_URL) -> dict[str, Any]:
    status = await check_api_models(api_url)
    return status.to_dict()


@app.get("/api/llm/autodetect")
async def autodetect_llm() -> dict[str, Any]:
    status = await auto_detect_api()
    return status.to_dict()


@app.post("/api/telemetry/config")
async def update_telemetry_config(body: TelemetryConfigUpdate) -> dict[str, Any]:
    if body.lhm_url is not None:
        orchestrator.collector.set_lhm_url(body.lhm_url)
    if body.sampling_interval_ms is not None:
        orchestrator.set_sampling_interval_ms(body.sampling_interval_ms)
    sample = await orchestrator.collector.collect()
    orchestrator.latest_telemetry = sample
    return {
        "status": "ok",
        "lhm_url": orchestrator.collector.lhm_url,
        "sampling_interval_ms": orchestrator.sampling_interval_ms,
        "sample": sample.to_dict(),
    }


@app.get("/api/telemetry/latest")
async def get_latest_telemetry() -> dict[str, Any]:
    if orchestrator.latest_telemetry is None:
        sample = await orchestrator.collector.collect()
        orchestrator.latest_telemetry = sample
    return orchestrator.latest_telemetry.to_dict()


@app.post("/api/benchmark/start")
async def start_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    return await orchestrator.start_benchmark(config)


@app.post("/api/benchmark/abort")
async def abort_benchmark() -> dict[str, Any]:
    return await orchestrator.abort_benchmark()


@app.get("/api/benchmark/last-report")
async def get_last_report() -> dict[str, Any]:
    if orchestrator.last_report is None:
        raise HTTPException(status_code=404, detail="Nenhum relatório disponível ainda.")
    return orchestrator.last_report


@app.get("/api/benchmark/export/csv")
async def export_last_report_csv() -> PlainTextResponse:
    if orchestrator.last_report is None:
        raise HTTPException(status_code=404, detail="Nenhum relatório disponível ainda.")
    csv_text = build_report_csv(orchestrator.last_report)
    return PlainTextResponse(content=csv_text, media_type="text/csv; charset=utf-8")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await orchestrator.ws_manager.connect(ws)
    try:
        if orchestrator.latest_telemetry is not None:
            await ws.send_json(
                {"type": "telemetry", "data": orchestrator.latest_telemetry.to_dict()}
            )
        while True:
            # Mantém conexão aberta; aceita pings do cliente
            await ws.receive_text()
    except WebSocketDisconnect:
        orchestrator.ws_manager.disconnect(ws)
    except Exception:
        orchestrator.ws_manager.disconnect(ws)


# Serve arquivos estáticos do frontend 100% offline
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))
