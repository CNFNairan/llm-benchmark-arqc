"""
Módulo de telemetria de hardware multiplataforma (Windows e Ubuntu Linux).

Fontes suportadas (com fallback automático e gracioso):
- Windows:
  1. LibreHardwareMonitor (HTTP JSON em http://localhost:8085/data.json)
  2. Fallback NVIDIA via pynvml ou nvidia-smi
  3. Fallback CPU + RAM via psutil
- Linux (Ubuntu):
  1. NVIDIA via nvidia-smi (ou pynvml)
  2. Fallback AMD / genérico via /sys/class/drm e /sys/class/thermal
  3. Fallback CPU + RAM via psutil
"""

from __future__ import annotations

import asyncio
import glob
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import httpx
import psutil

try:
    import pynvml  # type: ignore

    _HAS_PYNVML = True
except Exception:
    pynvml = None
    _HAS_PYNVML = False


@dataclass
class TelemetrySample:
    """Amostra pontual de telemetria de hardware."""

    timestamp: float
    os_name: str
    os_detail: str
    telemetry_source: str
    telemetry_warning: Optional[str] = None

    # CPU & RAM (psutil)
    cpu_percent: float = 0.0
    cpu_temp_c: Optional[float] = None
    ram_used_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_percent: float = 0.0

    # GPU & VRAM
    gpu_available: bool = False
    gpu_name: str = "Não detectada"
    gpu_percent: Optional[float] = None
    gpu_temp_c: Optional[float] = None
    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    vram_percent: Optional[float] = None
    gpu_shared_used_gb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SpilloverResult:
    """Resultado da análise de spillover (VRAM -> RAM)."""

    detected: bool = False
    reason: str = "Sem spillover detectado"
    vram_peak_percent: Optional[float] = None
    ram_delta_gb: float = 0.0
    shared_vram_peak_gb: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_lhm_value(raw_value: Optional[str]) -> tuple[Optional[float], str]:
    """
    Converte strings de valores do LibreHardwareMonitor como:
    '45,2 %', '6144,0 MB', '6.12 GB', '68,5 °C', '1 024,5 MB'
    em (valor_float, unidade_normalizada).
    """
    if not raw_value or not isinstance(raw_value, str):
        return None, ""
    cleaned = raw_value.strip().replace("\u00a0", " ")
    if not cleaned or cleaned == "-":
        return None, ""

    # Captura sinal, número (com espaços de milhar, vírgula ou ponto) e unidade
    match = re.match(r"^([+-]?\d[\d\s.,]*)\s*(.*)$", cleaned)
    if not match:
        return None, ""

    num_str, unit = match.group(1), match.group(2).strip()
    num_str = num_str.replace(" ", "")

    # Trata separador decimal vírgula vs ponto
    if "," in num_str and "." in num_str:
        # Assume último separador como decimal
        if num_str.rfind(",") > num_str.rfind("."):
            num_str = num_str.replace(".", "").replace(",", ".")
        else:
            num_str = num_str.replace(",", "")
    elif "," in num_str:
        num_str = num_str.replace(",", ".")

    try:
        value = float(num_str)
    except ValueError:
        return None, unit

    return value, unit


def _to_gb(value: Optional[float], unit: str) -> Optional[float]:
    """Converte unidade de memória (KB/MB/GB/TB) para GB."""
    if value is None:
        return None
    u = unit.upper()
    if "TB" in u:
        return round(value * 1024.0, 3)
    if "GB" in u or "GIB" in u:
        return round(value, 3)
    if "MB" in u or "MIB" in u:
        return round(value / 1024.0, 3)
    if "KB" in u or "KIB" in u:
        return round(value / (1024.0 * 1024.0), 4)
    # Se sem unidade explícita e valor muito alto (> 64), assume MB
    if value > 64.0:
        return round(value / 1024.0, 3)
    return round(value, 3)


def _iter_lhm_sensors(node: dict[str, Any], category: str = "") -> list[dict[str, Any]]:
    """Percorre recursivamente os nós filhos de um hardware no JSON do LHM."""
    sensors: list[dict[str, Any]] = []
    node_text = str(node.get("Text", ""))
    node_type = str(node.get("Type", ""))
    children = node.get("Children") or []

    # Nós intermediários representam categorias: Load, Temperature, Data, SmallData, etc.
    current_cat = category
    if children and node_text in {
        "Load",
        "Temperatures",
        "Temperature",
        "Data",
        "SmallData",
        "Clocks",
        "Powers",
        "Fans",
        "Controls",
        "Factor",
        "Throughput",
    }:
        current_cat = node_text

    if not children and "Value" in node:
        sensors.append(
            {
                "text": node_text,
                "value": node.get("Value"),
                "type": node_type or current_cat,
                "category": current_cat,
                "sensor_id": str(node.get("SensorId", "")),
            }
        )
    else:
        for child in children:
            if isinstance(child, dict):
                sensors.extend(_iter_lhm_sensors(child, current_cat))

    return sensors


def _collect_hardware_nodes(root: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Coleta nós de hardware (CPU, GPU, RAM, etc.) da árvore JSON do LibreHardwareMonitor.
    A estrutura típica é: Root -> Computer -> [Motherboard, CPU, RAM, GPU 1, GPU 2, ...]
    """
    hw_nodes: list[dict[str, Any]] = []

    def walk(node: dict[str, Any], depth: int = 0) -> None:
        children = node.get("Children") or []
        img = str(node.get("ImageURL", "")).lower()
        # Nós de hardware geralmente possuem ImageURL específica (cpu.png, ati.png, nvidia.png, intel.png, gpu)
        # ou estão na profundidade 2 (Root -> PC -> Hardware)
        is_hw_icon = any(
            token in img
            for token in (
                "cpu",
                "ati",
                "amd",
                "nvidia",
                "intel",
                "gpu",
                "ram",
                "mainboard",
                "hdd",
            )
        )
        if depth >= 2 and (is_hw_icon or children):
            # Verifica se os filhos diretos são categorias de sensores (Load, Temperatures, Data...)
            child_texts = {str(c.get("Text", "")) for c in children if isinstance(c, dict)}
            if child_texts & {"Load", "Temperatures", "Data", "SmallData", "Clocks", "Powers"}:
                hw_nodes.append(node)
                return
        for child in children:
            if isinstance(child, dict):
                walk(child, depth + 1)

    walk(root, 0)
    return hw_nodes


def parse_lhm_json(data: dict[str, Any]) -> dict[str, Any]:
    """
    Parser recursivo robusto para o JSON do LibreHardwareMonitor (/data.json).
    Extrai automaticamente GPU (AMD, NVIDIA ou Intel), uso %, VRAM dedicada,
    memória compartilhada D3D, temperatura da GPU e temperatura da CPU.
    """
    hw_nodes = _collect_hardware_nodes(data)
    gpu_candidates: list[dict[str, Any]] = []
    cpu_temp_c: Optional[float] = None

    for hw in hw_nodes:
        name = str(hw.get("Text", "")).strip()
        name_lower = name.lower()
        img = str(hw.get("ImageURL", "")).lower()
        sensors = _iter_lhm_sensors(hw)

        sensor_texts_lower = [s["text"].lower() for s in sensors]

        # Identifica CPU para temperatura
        is_cpu = (
            "cpu" in img
            or any(k in name_lower for k in ("ryzen", "intel core", "xeon", "athlon", "pentium", "celeron", "processor"))
            or any("cpu package" in t or "tctl/tdie" in t or "cpu total" in t for t in sensor_texts_lower)
        )
        if is_cpu and cpu_temp_c is None:
            preferred_cpu_temp = None
            fallback_cpu_temp = None
            for s in sensors:
                cat = (s["category"] + " " + s["type"]).lower()
                t = s["text"].lower()
                if "temp" in cat or "°c" in str(s["value"]).lower():
                    val, _ = _parse_lhm_value(s["value"])
                    if val is None or val <= 0:
                        continue
                    if any(p in t for p in ("cpu package", "core (tctl/tdie)", "tctl/tdie", "package")):
                        preferred_cpu_temp = val
                        break
                    if fallback_cpu_temp is None and "distance" not in t:
                        fallback_cpu_temp = val
            cpu_temp_c = preferred_cpu_temp if preferred_cpu_temp is not None else fallback_cpu_temp

        # Identifica GPU (AMD, NVIDIA, Intel)
        has_gpu_sensors = any(
            k in t
            for t in sensor_texts_lower
            for k in ("gpu core", "gpu memory", "d3d dedicated", "d3d shared", "d3d 3d")
        )
        is_gpu = (
            any(k in img for k in ("ati", "nvidia", "gpu"))
            or ("intel" in img and not is_cpu)
            or (
                not is_cpu
                and any(
                    k in name_lower
                    for k in (
                        "radeon",
                        "geforce",
                        "rtx",
                        "gtx",
                        "quadro",
                        "intel(r) iris",
                        "iris",
                        "uhd graphics",
                        "hd graphics",
                        "arc",
                        "vega",
                        "rx ",
                        "amd radeon",
                        "nvidia",
                    )
                )
            )
            or has_gpu_sensors
        )

        if not is_gpu:
            continue

        gpu_load: Optional[float] = None
        gpu_load_fallback: Optional[float] = None
        gpu_temp: Optional[float] = None
        gpu_temp_hotspot: Optional[float] = None
        vram_used_gb: Optional[float] = None
        vram_used_d3d_gb: Optional[float] = None
        vram_total_gb: Optional[float] = None
        vram_free_gb: Optional[float] = None
        vram_load_pct: Optional[float] = None
        shared_used_gb: Optional[float] = None

        for s in sensors:
            t = s["text"].lower()
            cat = (s["category"] + " " + s["type"]).lower()
            val, unit = _parse_lhm_value(s["value"])
            if val is None:
                continue

            # Uso da GPU (%)
            if "load" in cat or unit == "%":
                if t == "gpu core" or "gpu core" in t:
                    gpu_load = round(val, 1)
                elif t in ("d3d 3d", "gpu 3d", "3d") and gpu_load is None:
                    gpu_load_fallback = round(val, 1)
                elif "gpu memory" in t and unit == "%":
                    vram_load_pct = round(val, 1)

            # Temperatura da GPU (°C)
            if "temp" in cat or "°c" in unit.lower() or "c" == unit.lower():
                if "gpu core" in t or t == "gpu" or "gpu temperature" in t:
                    gpu_temp = round(val, 1)
                elif "hot spot" in t or "hotspot" in t:
                    gpu_temp_hotspot = round(val, 1)
                elif gpu_temp is None and "memory" not in t and "vrm" not in t:
                    gpu_temp = round(val, 1)

            # Memória / VRAM (Data / SmallData)
            if "data" in cat or any(u in unit.upper() for u in ("MB", "GB", "KB", "MIB", "GIB")):
                gb_val = _to_gb(val, unit)
                if "d3d dedicated memory used" in t:
                    vram_used_d3d_gb = gb_val
                elif "gpu memory used" in t:
                    vram_used_gb = gb_val
                elif "gpu memory total" in t or "d3d dedicated memory total" in t:
                    vram_total_gb = gb_val
                elif "gpu memory free" in t:
                    vram_free_gb = gb_val
                elif "d3d shared memory used" in t or "shared memory used" in t:
                    shared_used_gb = gb_val

        final_load = gpu_load if gpu_load is not None else gpu_load_fallback
        final_temp = gpu_temp if gpu_temp is not None else gpu_temp_hotspot
        final_vram_used = vram_used_gb if vram_used_gb is not None else vram_used_d3d_gb

        if vram_total_gb is None and final_vram_used is not None and vram_free_gb is not None:
            vram_total_gb = round(final_vram_used + vram_free_gb, 3)

        vram_pct: Optional[float] = vram_load_pct
        if final_vram_used is not None and vram_total_gb and vram_total_gb > 0:
            vram_pct = round((final_vram_used / vram_total_gb) * 100.0, 1)

        # Pontuação para priorizar GPU dedicada quando houver múltiplas GPUs (ex: notebook)
        score = 0.0
        if vram_total_gb:
            score += vram_total_gb * 10.0
        if final_load is not None:
            score += 5.0 + (final_load / 20.0)
        if final_temp is not None:
            score += 2.0
        if any(k in name_lower for k in ("rtx", "gtx", "rx ", "geforce", "arc")):
            score += 15.0

        gpu_candidates.append(
            {
                "score": score,
                "gpu_name": name or "GPU Detectada (LHM)",
                "gpu_percent": final_load,
                "gpu_temp_c": final_temp,
                "vram_used_gb": final_vram_used,
                "vram_total_gb": vram_total_gb,
                "vram_percent": vram_pct,
                "gpu_shared_used_gb": shared_used_gb,
            }
        )

    best_gpu = max(gpu_candidates, key=lambda x: x["score"]) if gpu_candidates else None
    return {
        "gpu": best_gpu,
        "cpu_temp_c": round(cpu_temp_c, 1) if cpu_temp_c is not None else None,
    }


def _read_nvidia_smi() -> Optional[dict[str, Any]]:
    """Consulta GPU NVIDIA via pynvml (se disponível) ou subprocesso nvidia-smi."""
    # 1. Tenta pynvml primeiro (mais rápido e sem spawn de processo)
    if _HAS_PYNVML and pynvml is not None:
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count > 0:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                raw_name = pynvml.nvmlDeviceGetName(handle)
                name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                used_gb = round(mem.used / (1024.0**3), 3)
                total_gb = round(mem.total / (1024.0**3), 3)
                pct = round((mem.used / mem.total) * 100.0, 1) if mem.total > 0 else None
                return {
                    "gpu_name": name,
                    "gpu_percent": float(util.gpu),
                    "gpu_temp_c": float(temp),
                    "vram_used_gb": used_gb,
                    "vram_total_gb": total_gb,
                    "vram_percent": pct,
                    "gpu_shared_used_gb": None,
                    "source_label": "NVIDIA (pynvml)",
                }
        except Exception:
            pass

    # 2. Fallback para CLI nvidia-smi
    nvidia_smi_bin = shutil.which("nvidia-smi")
    if not nvidia_smi_bin:
        return None

    try:
        creationflags = 0
        if platform.system() == "Windows":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [
                nvidia_smi_bin,
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
            creationflags=creationflags,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None

        def _safe_float(s: str) -> Optional[float]:
            try:
                return float(s)
            except ValueError:
                return None

        name = parts[0]
        gpu_util = _safe_float(parts[1])
        mem_used_mb = _safe_float(parts[2])
        mem_total_mb = _safe_float(parts[3])
        gpu_temp = _safe_float(parts[4])

        used_gb = round(mem_used_mb / 1024.0, 3) if mem_used_mb is not None else None
        total_gb = round(mem_total_mb / 1024.0, 3) if mem_total_mb is not None else None
        pct = (
            round((mem_used_mb / mem_total_mb) * 100.0, 1)
            if (mem_used_mb is not None and mem_total_mb and mem_total_mb > 0)
            else None
        )

        return {
            "gpu_name": name,
            "gpu_percent": round(gpu_util, 1) if gpu_util is not None else None,
            "gpu_temp_c": round(gpu_temp, 1) if gpu_temp is not None else None,
            "vram_used_gb": used_gb,
            "vram_total_gb": total_gb,
            "vram_percent": pct,
            "gpu_shared_used_gb": None,
            "source_label": "NVIDIA-SMI",
        }
    except Exception:
        return None


def _read_linux_drm_and_thermal() -> tuple[Optional[dict[str, Any]], Optional[float]]:
    """Fallback no Linux para GPUs AMD/Intel via /sys/class/drm e temperatura CPU via /sys/class/thermal."""
    gpu_info: Optional[dict[str, Any]] = None
    cpu_temp: Optional[float] = None

    # Tenta ler sensores DRM (comum em GPUs AMD amdgpu)
    for card_path in sorted(glob.glob("/sys/class/drm/card[0-9]/device")):
        busy_file = os.path.join(card_path, "gpu_busy_percent")
        vram_used_file = os.path.join(card_path, "mem_info_vram_used")
        vram_total_file = os.path.join(card_path, "mem_info_vram_total")

        if not (os.path.exists(busy_file) or os.path.exists(vram_used_file)):
            continue

        def _read_int(path: str) -> Optional[int]:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    return int(f.read().strip())
            except Exception:
                return None

        busy = _read_int(busy_file)
        vram_used_b = _read_int(vram_used_file)
        vram_total_b = _read_int(vram_total_file)

        temp_c: Optional[float] = None
        for hwmon_temp in glob.glob(os.path.join(card_path, "hwmon", "hwmon*", "temp1_input")):
            raw_t = _read_int(hwmon_temp)
            if raw_t is not None and raw_t > 0:
                temp_c = round(raw_t / 1000.0, 1)
                break

        used_gb = round(vram_used_b / (1024.0**3), 3) if vram_used_b is not None else None
        total_gb = round(vram_total_b / (1024.0**3), 3) if vram_total_b is not None else None
        vram_pct = (
            round((vram_used_b / vram_total_b) * 100.0, 1)
            if (vram_used_b is not None and vram_total_b and vram_total_b > 0)
            else None
        )

        gpu_info = {
            "gpu_name": f"Linux GPU ({os.path.basename(os.path.dirname(card_path))})",
            "gpu_percent": float(busy) if busy is not None else None,
            "gpu_temp_c": temp_c,
            "vram_used_gb": used_gb,
            "vram_total_gb": total_gb,
            "vram_percent": vram_pct,
            "gpu_shared_used_gb": None,
            "source_label": "Linux DRM (/sys/class/drm)",
        }
        break

    # Temperatura de CPU no Linux
    try:
        temps = psutil.sensors_temperatures()  # type: ignore[attr-defined]
        if temps:
            for key in ("coretemp", "k10temp", "zenpower", "acpitz", "x86_pkg_temp"):
                if key in temps and temps[key]:
                    cpu_temp = round(temps[key][0].current, 1)
                    break
    except Exception:
        pass

    if cpu_temp is None:
        for zone in sorted(glob.glob("/sys/class/thermal/thermal_zone*/temp")):
            try:
                with open(zone, "r", encoding="utf-8") as f:
                    val = int(f.read().strip())
                if 1000 < val < 130000:
                    cpu_temp = round(val / 1000.0, 1)
                    break
            except Exception:
                continue

    return gpu_info, cpu_temp


def detect_spillover(
    baseline_ram_gb: float,
    samples: list[TelemetrySample],
) -> SpilloverResult:
    """
    Detector automático de Spillover (VRAM -> RAM):
    Marca Spillover = Sim se:
      (a) VRAM dedicada atingir >= 90% da capacidade E a RAM do sistema subir >= 0,5 GB acima do baseline, OU
      (b) uso de memória compartilhada da GPU (D3D Shared Memory Used) ultrapassar 1,0 GB.
    """
    if not samples:
        return SpilloverResult(detected=False, reason="Sem amostras para análise")

    peak_ram = max(s.ram_used_gb for s in samples)
    ram_delta = round(peak_ram - baseline_ram_gb, 3)

    vram_pcts = [s.vram_percent for s in samples if s.vram_percent is not None]
    peak_vram_pct = round(max(vram_pcts), 1) if vram_pcts else None

    shared_vals = [s.gpu_shared_used_gb for s in samples if s.gpu_shared_used_gb is not None]
    peak_shared_gb = round(max(shared_vals), 3) if shared_vals else None

    reasons: list[str] = []

    if peak_vram_pct is not None and peak_vram_pct >= 90.0 and ram_delta >= 0.5:
        reasons.append(
            f"VRAM dedicada atingiu {peak_vram_pct:.1f}% (>=90%) e RAM subiu +{ram_delta:.2f} GB (>=0,5 GB)"
        )

    if peak_shared_gb is not None and peak_shared_gb > 1.0:
        reasons.append(f"Memória compartilhada da GPU atingiu {peak_shared_gb:.2f} GB (>1,0 GB)")

    if reasons:
        return SpilloverResult(
            detected=True,
            reason=" | ".join(reasons),
            vram_peak_percent=peak_vram_pct,
            ram_delta_gb=ram_delta,
            shared_vram_peak_gb=peak_shared_gb,
        )

    return SpilloverResult(
        detected=False,
        reason="Sem spillover detectado",
        vram_peak_percent=peak_vram_pct,
        ram_delta_gb=ram_delta,
        shared_vram_peak_gb=peak_shared_gb,
    )


class TelemetryCollector:
    """Coletor assíncrono de telemetria multiplataforma."""

    def __init__(self, lhm_url: str = "http://localhost:8085/data.json") -> None:
        self.lhm_url = lhm_url.strip()
        self.system = platform.system()  # 'Windows', 'Linux', 'Darwin'
        self.os_detail = self._detect_os_detail()
        self._http_client: Optional[httpx.AsyncClient] = None
        # Inicializa leitura de CPU do psutil para evitar primeiro valor 0.0
        psutil.cpu_percent(interval=None)

    def _detect_os_detail(self) -> str:
        if self.system == "Windows":
            return f"Windows {platform.release()}"
        if self.system == "Linux":
            # Tenta ler PRETTY_NAME de /etc/os-release (ex: Ubuntu 24.04 LTS)
            try:
                with open("/etc/os-release", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("PRETTY_NAME="):
                            return line.split("=", 1)[1].strip().strip('"')
            except Exception:
                pass
            return f"Linux {platform.release()}"
        return f"{self.system} {platform.release()}"

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=httpx.Timeout(0.8, connect=0.4))
        return self._http_client

    async def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()

    def set_lhm_url(self, url: str) -> None:
        self.lhm_url = url.strip()

    async def _fetch_lhm(self) -> Optional[dict[str, Any]]:
        if not self.lhm_url:
            return None
        try:
            client = await self._get_client()
            resp = await client.get(self.lhm_url)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return parse_lhm_json(data)
        except Exception:
            return None
        return None

    async def collect(self) -> TelemetrySample:
        """Coleta uma amostra completa sem nunca lançar exceção por sensor ausente."""
        now = time.time()
        cpu_pct = round(psutil.cpu_percent(interval=None), 1)
        vm = psutil.virtual_memory()
        ram_used_gb = round(vm.used / (1024.0**3), 3)
        ram_total_gb = round(vm.total / (1024.0**3), 3)
        ram_pct = round(vm.percent, 1)

        sample = TelemetrySample(
            timestamp=now,
            os_name=self.system,
            os_detail=self.os_detail,
            telemetry_source="CPU+RAM (psutil)",
            cpu_percent=cpu_pct,
            ram_used_gb=ram_used_gb,
            ram_total_gb=ram_total_gb,
            ram_percent=ram_pct,
        )

        # --- WINDOWS ---
        if self.system == "Windows":
            lhm_parsed = await self._fetch_lhm()
            if lhm_parsed is not None:
                sample.cpu_temp_c = lhm_parsed.get("cpu_temp_c")
                gpu = lhm_parsed.get("gpu")
                if gpu:
                    sample.gpu_available = True
                    sample.gpu_name = gpu["gpu_name"]
                    sample.gpu_percent = gpu["gpu_percent"]
                    sample.gpu_temp_c = gpu["gpu_temp_c"]
                    sample.vram_used_gb = gpu["vram_used_gb"]
                    sample.vram_total_gb = gpu["vram_total_gb"]
                    sample.vram_percent = gpu["vram_percent"]
                    sample.gpu_shared_used_gb = gpu["gpu_shared_used_gb"]
                    sample.telemetry_source = "LHM (:8085)"
                    return sample
                else:
                    sample.telemetry_source = "LHM (:8085) — Sem GPU"
                    sample.telemetry_warning = (
                        "LibreHardwareMonitor conectado, mas nenhuma GPU foi identificada no JSON."
                    )
                    return sample

            # Fallback NVIDIA no Windows se LHM não estiver aberto
            nv = await asyncio.to_thread(_read_nvidia_smi)
            if nv:
                sample.gpu_available = True
                sample.gpu_name = nv["gpu_name"]
                sample.gpu_percent = nv["gpu_percent"]
                sample.gpu_temp_c = nv["gpu_temp_c"]
                sample.vram_used_gb = nv["vram_used_gb"]
                sample.vram_total_gb = nv["vram_total_gb"]
                sample.vram_percent = nv["vram_percent"]
                sample.telemetry_source = nv["source_label"]
                sample.telemetry_warning = (
                    "LHM indisponível em :8085; usando fallback NVIDIA."
                )
                return sample

            sample.telemetry_source = "CPU+RAM (psutil)"
            sample.telemetry_warning = (
                "LibreHardwareMonitor não encontrado em "
                f"{self.lhm_url}. Abra o LHM e ative Options > Remote Web Server (porta 8085) para telemetria de GPU."
            )
            return sample

        # --- LINUX (Ubuntu) ---
        if self.system == "Linux":
            nv = await asyncio.to_thread(_read_nvidia_smi)
            _, cpu_temp = await asyncio.to_thread(_read_linux_drm_and_thermal)
            sample.cpu_temp_c = cpu_temp

            if nv:
                sample.gpu_available = True
                sample.gpu_name = nv["gpu_name"]
                sample.gpu_percent = nv["gpu_percent"]
                sample.gpu_temp_c = nv["gpu_temp_c"]
                sample.vram_used_gb = nv["vram_used_gb"]
                sample.vram_total_gb = nv["vram_total_gb"]
                sample.vram_percent = nv["vram_percent"]
                sample.telemetry_source = nv["source_label"]
                return sample

            drm_gpu, _ = await asyncio.to_thread(_read_linux_drm_and_thermal)
            if drm_gpu:
                sample.gpu_available = True
                sample.gpu_name = drm_gpu["gpu_name"]
                sample.gpu_percent = drm_gpu["gpu_percent"]
                sample.gpu_temp_c = drm_gpu["gpu_temp_c"]
                sample.vram_used_gb = drm_gpu["vram_used_gb"]
                sample.vram_total_gb = drm_gpu["vram_total_gb"]
                sample.vram_percent = drm_gpu["vram_percent"]
                sample.telemetry_source = drm_gpu["source_label"]
                return sample

            sample.telemetry_source = "CPU+RAM (psutil)"
            sample.telemetry_warning = (
                "GPU NVIDIA (nvidia-smi) ou sensores DRM não detectados; monitorando CPU e RAM."
            )
            return sample

        # --- OUTROS SOs ---
        sample.telemetry_warning = "SO sem driver de GPU configurado; monitorando apenas CPU e RAM."
        return sample
