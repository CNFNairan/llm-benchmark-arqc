"""
Servidor principal FastAPI do LLM Benchmark Studio (ARQC).

- Serve o frontend estático (100% offline) na raiz http://localhost:8000
- Transmite telemetria de hardware a cada 300 ms via WebSocket (/ws)
- Orquestra a Bateria Padronizada (Baseline 2s + 1 Cold + 3 Warm) e Teste Rápido (1 execução)
- Permite abortar a qualquer momento e exportar resultados completos (JSON/CSV/TSV)
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.lmstudio_client import (
    DEFAULT_API_URL,
    auto_detect_api,
    check_api_models,
    normalize_api_url,
    run_streaming_completion,
)
from backend.telemetry import (
    SpilloverResult,
    TelemetryCollector,
    TelemetrySample,
    detect_spillover,
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

DEFAULT_SYSTEM_PROMPT = (
    "Você é um assistente técnico especialista em Arquitetura de Computadores. "
    "Responda em Português (Brasil) de forma clara, objetiva e bem estruturada."
)

DEFAULT_BENCHMARK_PROMPT = (
    "Explique detalhadamente como funciona a hierarquia de memória em computadores modernos "
    "(registradores, caches L1, L2, L3, memória RAM e armazenamento secundário), "
    "abordando os princípios de localidade temporal e espacial, políticas de escrita "
    "(write-through vs write-back) e o impacto de cache misses no desempenho do pipeline da CPU."
)


class BenchmarkConfig(BaseModel):
    api_url: str = Field(default=DEFAULT_API_URL)
    lhm_url: str = Field(default="http://localhost:8085/data.json")
    model: Optional[str] = None
    model_id: Optional[str] = None
    mode: str = Field(default="battery")  # "battery" (1 Cold + 3 Warm) ou "quick" (1 run)
    prompt: str = Field(default=DEFAULT_BENCHMARK_PROMPT)
    system_prompt: str = Field(default=DEFAULT_SYSTEM_PROMPT)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=16, le=8192)
    seed: int = Field(default=42)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    pause_seconds: float = Field(default=3.0, ge=0.0, le=30.0)
    # Metadados do integrante / experimento
    member_name: str = Field(default="")
    quantization: str = Field(default="Q4_K_M")
    context_length: str = Field(default="4096")
    notes: str = Field(default="")


class TelemetryConfigUpdate(BaseModel):
    lhm_url: str


@dataclass
class RunRecord:
    phase: str  # "baseline", "cold", "warm_1", "warm_2", "warm_3", "quick"
    label: str
    ttft_ms: Optional[float] = None
    decode_time_s: Optional[float] = None
    total_time_s: Optional[float] = None
    tokens_generated: Optional[int] = None
    tokens_per_second: Optional[float] = None
    token_source: Optional[str] = None
    vram_peak_gb: Optional[float] = None
    vram_peak_percent: Optional[float] = None
    ram_peak_gb: Optional[float] = None
    ram_delta_gb: Optional[float] = None
    gpu_max_percent: Optional[float] = None
    gpu_max_temp_c: Optional[float] = None
    cpu_max_percent: Optional[float] = None
    cpu_max_temp_c: Optional[float] = None
    gpu_shared_peak_gb: Optional[float] = None
    spillover: bool = False
    spillover_reason: str = "Sem spillover detectado"
    response_text: str = ""
    samples_count: int = 0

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


class BenchmarkOrchestrator:
    """Mantém estado global da telemetria, sessões de benchmark e cancelamento."""

    def __init__(self) -> None:
        self.collector = TelemetryCollector()
        self.ws_manager = ConnectionManager()
        self.latest_telemetry: Optional[TelemetrySample] = None
        self.telemetry_task: Optional[asyncio.Task[Any]] = None

        self.is_running: bool = False
        self.current_task: Optional[asyncio.Task[Any]] = None
        self.cancel_event = asyncio.Event()
        self.active_run_samples: Optional[list[TelemetrySample]] = None
        self.session_timeseries: list[dict[str, Any]] = []
        self.last_report: Optional[dict[str, Any]] = None

    async def start_telemetry_loop(self) -> None:
        async def _loop() -> None:
            while True:
                try:
                    sample = await self.collector.collect()
                    self.latest_telemetry = sample
                    if self.active_run_samples is not None:
                        self.active_run_samples.append(sample)
                    if self.is_running:
                        self.session_timeseries.append(sample.to_dict())
                    await self.ws_manager.broadcast(
                        {"type": "telemetry", "data": sample.to_dict()}
                    )
                except asyncio.CancelledError:
                    break
                except Exception:
                    pass
                await asyncio.sleep(0.3)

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
        return {"status": "started", "model": selected_model, "mode": config.mode}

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
                vram_peak_gb=_avg_samples([s.vram_used_gb for s in baseline_samples], 3),
                vram_peak_percent=_avg_samples([s.vram_percent for s in baseline_samples], 1),
                ram_peak_gb=baseline_ram_gb,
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
                if self.latest_telemetry is not None:
                    run_samples.append(self.latest_telemetry)
                self.active_run_samples = run_samples

                async def _on_token(text_piece: str, chunk_count: int, elapsed: float) -> None:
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
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    seed=config.seed,
                    top_p=config.top_p,
                    on_token=_on_token,
                    cancel_event=self.cancel_event,
                )

                self.active_run_samples = None
                hw_stats, spillover = self._summarize_samples(run_samples, baseline_ram_gb)

                record = RunRecord(
                    phase=phase_key,
                    label=phase_label,
                    ttft_ms=metrics.ttft_ms,
                    decode_time_s=metrics.decode_time_s,
                    total_time_s=metrics.total_time_s,
                    tokens_generated=metrics.tokens_generated,
                    tokens_per_second=metrics.tokens_per_second,
                    token_source=metrics.token_source,
                    vram_peak_gb=hw_stats["vram_peak_gb"],
                    vram_peak_percent=hw_stats["vram_peak_percent"],
                    ram_peak_gb=hw_stats["ram_peak_gb"],
                    ram_delta_gb=spillover.ram_delta_gb,
                    gpu_max_percent=hw_stats["gpu_max_percent"],
                    gpu_max_temp_c=hw_stats["gpu_max_temp_c"],
                    cpu_max_percent=hw_stats["cpu_max_percent"],
                    cpu_max_temp_c=hw_stats["cpu_max_temp_c"],
                    gpu_shared_peak_gb=hw_stats["gpu_shared_peak_gb"],
                    spillover=spillover.detected,
                    spillover_reason=spillover.reason,
                    response_text=metrics.response_text,
                    samples_count=len(run_samples),
                )
                runs.append(record)

                await self.ws_manager.broadcast(
                    {"type": "run_completed", "run": record.to_dict()}
                )

                # Pausa configurável entre rodadas
                if idx < total_steps and config.pause_seconds > 0:
                    await self._sleep_interruptible(
                        config.pause_seconds,
                        f"Pausa de estabilização antes da rodada {idx + 1}/{total_steps}",
                    )

            warm_runs = [r for r in runs if r.phase.startswith("warm_")]
            warm_avg = self._compute_warm_average(warm_runs)

            latest = self.latest_telemetry
            report = {
                "timestamp_utc": started_at,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                "mode": config.mode,
                "metadata": {
                    "member_name": config.member_name,
                    "model_id": model_id,
                    "quantization": config.quantization,
                    "context_length": config.context_length,
                    "notes": config.notes,
                    "api_url": api_url,
                    "os_detail": latest.os_detail if latest else self.collector.os_detail,
                    "gpu_name": latest.gpu_name if latest else "Não detectada",
                    "telemetry_source": latest.telemetry_source if latest else "Desconhecida",
                    "ram_total_gb": latest.ram_total_gb if latest else None,
                    "vram_total_gb": latest.vram_total_gb if latest else None,
                },
                "parameters": {
                    "temperature": config.temperature,
                    "max_tokens": config.max_tokens,
                    "seed": config.seed,
                    "top_p": config.top_p,
                    "pause_seconds": config.pause_seconds,
                    "system_prompt": config.system_prompt,
                    "prompt": config.prompt,
                },
                "runs": [r.to_dict() for r in runs],
                "warm_average": warm_avg,
                "telemetry_timeseries": self.session_timeseries,
            }
            self.last_report = report

            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_completed",
                    "report": {k: v for k, v in report.items() if k != "telemetry_timeseries"},
                }
            )

        except asyncio.CancelledError:
            self.active_run_samples = None
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_aborted",
                    "message": "Execução abortada pelo usuário.",
                }
            )
        except Exception as exc:
            self.active_run_samples = None
            await self.ws_manager.broadcast(
                {
                    "type": "benchmark_error",
                    "message": str(exc),
                }
            )
        finally:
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
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/api/defaults")
async def get_defaults() -> dict[str, Any]:
    return {
        "api_url": DEFAULT_API_URL,
        "lhm_url": orchestrator.collector.lhm_url,
        "prompt": DEFAULT_BENCHMARK_PROMPT,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "temperature": 0.0,
        "max_tokens": 512,
        "seed": 42,
        "top_p": 1.0,
        "pause_seconds": 3.0,
        "os_detail": orchestrator.collector.os_detail,
    }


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
    orchestrator.collector.set_lhm_url(body.lhm_url)
    sample = await orchestrator.collector.collect()
    orchestrator.latest_telemetry = sample
    return {"status": "ok", "lhm_url": orchestrator.collector.lhm_url, "sample": sample.to_dict()}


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
