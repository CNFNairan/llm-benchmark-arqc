/* ==========================================================================
   LLM Benchmark Studio (ARQC) — Frontend JS Puro (100% Offline)
   WebSocket telemetria 300ms + Gráfico Canvas nativo + Controle de Bateria
   ========================================================================== */

(() => {
  "use strict";

  const MAX_HISTORY = 200; // ~60 segundos a 300ms

  const state = {
    defaults: null,
    ws: null,
    isRunning: false,
    apiConnected: false,
    detectedModel: null,
    latestTelemetry: null,
    runs: [],
    warmAverage: null,
    lastReportSummary: null,
    history: {
      gpu: [],
      vram: [],
      cpu: [],
      ram: [],
    },
  };

  // Referências DOM
  const el = {
    dotApi: document.getElementById("dot-api"),
    valApiStatus: document.getElementById("val-api-status"),
    dotTelemetry: document.getElementById("dot-telemetry"),
    valTelemetrySource: document.getElementById("val-telemetry-source"),
    valOsDetail: document.getElementById("val-os-detail"),

    alertBanner: document.getElementById("alert-banner"),
    alertText: document.getElementById("alert-banner-text"),
    btnCloseAlert: document.getElementById("btn-close-alert"),

    kpiTps: document.getElementById("kpi-tps"),
    kpiTokenSource: document.getElementById("kpi-token-source"),
    kpiTtft: document.getElementById("kpi-ttft"),
    kpiGpuPct: document.getElementById("kpi-gpu-pct"),
    kpiGpuTemp: document.getElementById("kpi-gpu-temp"),
    kpiGpuName: document.getElementById("kpi-gpu-name"),
    kpiVramGb: document.getElementById("kpi-vram-gb"),
    kpiVramPct: document.getElementById("kpi-vram-pct"),
    kpiVramShared: document.getElementById("kpi-vram-shared"),
    kpiRamGb: document.getElementById("kpi-ram-gb"),
    kpiRamPct: document.getElementById("kpi-ram-pct"),
    kpiCpuPct: document.getElementById("kpi-cpu-pct"),
    kpiCpuTemp: document.getElementById("kpi-cpu-temp"),
    cardSpillover: document.getElementById("card-spillover"),
    kpiSpilloverVal: document.getElementById("kpi-spillover-val"),
    kpiSpilloverReason: document.getElementById("kpi-spillover-reason"),

    inputApiUrl: document.getElementById("input-api-url"),
    btnCheckApi: document.getElementById("btn-check-api"),
    btnPort1235: document.getElementById("btn-port-1235"),
    btnPort1234: document.getElementById("btn-port-1234"),
    btnAutodetect: document.getElementById("btn-autodetect"),

    inputLhmUrl: document.getElementById("input-lhm-url"),
    btnApplyLhm: document.getElementById("btn-apply-lhm"),

    inputMember: document.getElementById("input-member"),
    inputQuant: document.getElementById("input-quant"),
    inputCtx: document.getElementById("input-ctx"),

    inputPrompt: document.getElementById("input-prompt"),
    inputSystemPrompt: document.getElementById("input-system-prompt"),
    btnRestoreDefaults: document.getElementById("btn-restore-defaults"),
    inputTemp: document.getElementById("input-temp"),
    inputMaxTokens: document.getElementById("input-max-tokens"),
    inputSeed: document.getElementById("input-seed"),
    inputTopP: document.getElementById("input-top-p"),
    inputPause: document.getElementById("input-pause"),

    btnStartBattery: document.getElementById("btn-start-battery"),
    btnStartQuick: document.getElementById("btn-start-quick"),
    btnAbort: document.getElementById("btn-abort"),

    canvas: document.getElementById("telemetry-canvas"),
    streamPhaseBadge: document.getElementById("stream-phase-badge"),
    streamLiveStats: document.getElementById("stream-live-stats"),
    progressFill: document.getElementById("progress-fill"),
    progressLabel: document.getElementById("progress-label"),
    streamOutput: document.getElementById("stream-output"),

    resultsTbody: document.getElementById("results-tbody"),
    resultsSummaryMeta: document.getElementById("results-summary-meta"),
    btnCopyTsv: document.getElementById("btn-copy-tsv"),
    btnExportCsv: document.getElementById("btn-export-csv"),
    btnExportJson: document.getElementById("btn-export-json"),

    toast: document.getElementById("toast"),
  };

  // ---------- Utilitários ----------
  function fmtNum(val, digits = 2, fallback = "—") {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
    return Number(val).toFixed(digits).replace(".", ",");
  }

  function showToast(msg, durationMs = 2800) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => el.toast.classList.add("hidden"), durationMs);
  }

  function showAlert(msg, isError = false) {
    el.alertText.textContent = msg;
    el.alertBanner.classList.toggle("alert-error", isError);
    el.alertBanner.classList.remove("hidden");
  }

  function hideAlert() {
    el.alertBanner.classList.add("hidden");
  }

  function updatePortChips() {
    const url = el.inputApiUrl.value.trim();
    el.btnPort1235.classList.toggle("active", url.includes(":1235"));
    el.btnPort1234.classList.toggle("active", url.includes(":1234"));
  }

  function setRunningUI(running) {
    state.isRunning = running;
    el.btnStartBattery.disabled = running;
    el.btnStartQuick.disabled = running;
    el.btnAbort.disabled = !running;
    el.streamPhaseBadge.classList.toggle("running", running);
    if (!running) {
      el.streamPhaseBadge.textContent = "Concluído / Ocioso";
    }
  }

  // ---------- Carregamento de Padrões ----------
  async function loadDefaults() {
    try {
      const resp = await fetch("/api/defaults");
      const data = await resp.json();
      state.defaults = data;
      el.inputApiUrl.value = data.api_url;
      el.inputLhmUrl.value = data.lhm_url;
      el.inputPrompt.value = data.prompt;
      el.inputSystemPrompt.value = data.system_prompt;
      el.inputTemp.value = data.temperature;
      el.inputMaxTokens.value = data.max_tokens;
      el.inputSeed.value = data.seed;
      el.inputTopP.value = data.top_p;
      el.inputPause.value = data.pause_seconds;
      el.valOsDetail.textContent = data.os_detail || "Local";
      updatePortChips();
    } catch (err) {
      showAlert("Falha ao carregar configurações padrão do servidor local.", true);
    }
  }

  function restoreDefaults() {
    if (!state.defaults) return;
    el.inputPrompt.value = state.defaults.prompt;
    el.inputSystemPrompt.value = state.defaults.system_prompt;
    el.inputTemp.value = state.defaults.temperature;
    el.inputMaxTokens.value = state.defaults.max_tokens;
    el.inputSeed.value = state.defaults.seed;
    el.inputTopP.value = state.defaults.top_p;
    el.inputPause.value = state.defaults.pause_seconds;
    showToast("Prompt e parâmetros restaurados para o padrão oficial.");
  }

  // ---------- Verificação da API Local (Bionic / LM Studio) ----------
  async function checkApiStatus(apiUrl) {
    const target = (apiUrl || el.inputApiUrl.value).trim();
    el.valApiStatus.textContent = "Verificando...";
    el.dotApi.className = "dot dot-warn";

    try {
      const resp = await fetch(`/api/llm/status?api_url=${encodeURIComponent(target)}`);
      const data = await resp.json();
      applyApiStatus(data);
    } catch (err) {
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Backend indisponível";
    }
  }

  async function autoDetectApi() {
    el.valApiStatus.textContent = "Auto-detectando...";
    el.dotApi.className = "dot dot-warn";
    try {
      const resp = await fetch("/api/llm/autodetect");
      const data = await resp.json();
      if (data.api_url) {
        el.inputApiUrl.value = data.api_url;
        updatePortChips();
      }
      applyApiStatus(data);
    } catch (err) {
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Erro na detecção";
    }
  }

  function applyApiStatus(data) {
    state.apiConnected = Boolean(data.connected && data.model_id);
    state.detectedModel = data.model_id || null;

    if (data.connected && data.model_id) {
      el.dotApi.className = "dot dot-ok";
      const portMatch = (data.api_url || "").match(/:(\d+)/);
      const portLabel = portMatch ? `:${portMatch[1]}` : "";
      el.valApiStatus.textContent = `${portLabel} · ${data.model_id}`;
      el.valApiStatus.title = `${data.api_url} — Modelo: ${data.model_id}`;
      hideAlert();
    } else if (data.connected && !data.model_id) {
      el.dotApi.className = "dot dot-warn";
      el.valApiStatus.textContent = "Conectado (Sem modelo)";
      showAlert(
        data.error || "Servidor local conectado, mas nenhum modelo está carregado no Bionic / LM Studio.",
        false
      );
    } else {
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Desconectado";
      showAlert(
        data.error || "API local desligada. Inicie o servidor no Bionic (porta 1235) ou LM Studio (porta 1234).",
        true
      );
    }
  }

  // ---------- Telemetria & Gráfico Canvas Nativo ----------
  function pushHistory(arr, value) {
    const clean = value === null || value === undefined || Number.isNaN(Number(value)) ? null : Number(value);
    arr.push(clean);
    if (arr.length > MAX_HISTORY) arr.shift();
  }

  function updateTelemetryUI(sample) {
    state.latestTelemetry = sample;

    // Badges superiores
    el.valOsDetail.textContent = sample.os_detail || sample.os_name || "Local";
    el.valTelemetrySource.textContent = sample.telemetry_source || "CPU+RAM";

    if (sample.gpu_available) {
      el.dotTelemetry.className = "dot dot-ok";
    } else {
      el.dotTelemetry.className = "dot dot-warn";
    }

    // GPU
    el.kpiGpuName.textContent = sample.gpu_name || "GPU não detectada";
    el.kpiGpuName.title = sample.gpu_name || "";
    el.kpiGpuPct.textContent =
      sample.gpu_percent !== null && sample.gpu_percent !== undefined
        ? `${fmtNum(sample.gpu_percent, 0)}%`
        : "N/D";
    el.kpiGpuTemp.textContent =
      sample.gpu_temp_c !== null && sample.gpu_temp_c !== undefined
        ? `${fmtNum(sample.gpu_temp_c, 0)} °C`
        : "-- °C";

    // VRAM
    if (sample.vram_used_gb !== null && sample.vram_used_gb !== undefined) {
      const totalStr =
        sample.vram_total_gb !== null && sample.vram_total_gb !== undefined
          ? `${fmtNum(sample.vram_total_gb, 1)} GB`
          : "? GB";
      el.kpiVramGb.textContent = `${fmtNum(sample.vram_used_gb, 2)} / ${totalStr}`;
      el.kpiVramPct.textContent =
        sample.vram_percent !== null && sample.vram_percent !== undefined
          ? `${fmtNum(sample.vram_percent, 0)}%`
          : "--%";
    } else {
      el.kpiVramGb.textContent = "N/D";
      el.kpiVramPct.textContent = "--%";
    }

    if (sample.gpu_shared_used_gb !== null && sample.gpu_shared_used_gb !== undefined) {
      el.kpiVramShared.textContent = `Compartilhada: ${fmtNum(sample.gpu_shared_used_gb, 2)} GB`;
    } else {
      el.kpiVramShared.textContent = sample.gpu_available
        ? "VRAM dedicada ativa"
        : "Sem sensor GPU";
    }

    // RAM
    el.kpiRamGb.textContent = `${fmtNum(sample.ram_used_gb, 1)} / ${fmtNum(sample.ram_total_gb, 1)}`;
    el.kpiRamPct.textContent = `${fmtNum(sample.ram_percent, 0)}%`;

    // CPU
    el.kpiCpuPct.textContent = `${fmtNum(sample.cpu_percent, 0)}%`;
    el.kpiCpuTemp.textContent =
      sample.cpu_temp_c !== null && sample.cpu_temp_c !== undefined
        ? `${fmtNum(sample.cpu_temp_c, 0)} °C`
        : "-- °C";

    // Atualiza histórico e desenha Canvas
    pushHistory(state.history.gpu, sample.gpu_percent);
    pushHistory(state.history.vram, sample.vram_percent);
    pushHistory(state.history.cpu, sample.cpu_percent);
    pushHistory(state.history.ram, sample.ram_percent);
    drawChart();
  }

  function drawChart() {
    const canvas = el.canvas;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width);
    const h = Math.floor(rect.height);

    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const padLeft = 36;
    const padRight = 10;
    const padTop = 12;
    const padBottom = 18;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Fundo
    ctx.fillStyle = "#060c17";
    ctx.fillRect(0, 0, w, h);

    // Linhas de grade horizontais (0%, 25%, 50%, 75%, 100%)
    ctx.strokeStyle = "rgba(36, 64, 102, 0.45)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#647b99";
    ctx.font = '10px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let pct = 0; pct <= 100; pct += 25) {
      const y = padTop + plotH - (pct / 100) * plotH;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.stroke();
      ctx.fillText(`${pct}%`, padLeft - 6, y);
    }

    // Função de desenho de série
    function plotSeries(values, color, lineWidth = 2) {
      if (!values.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.beginPath();
      let started = false;
      const offset = MAX_HISTORY - values.length;

      for (let i = 0; i < values.length; i++) {
        const v = values[i];
        if (v === null) {
          started = false;
          continue;
        }
        const clamped = Math.max(0, Math.min(100, v));
        const x = padLeft + ((offset + i) / (MAX_HISTORY - 1)) * plotW;
        const y = padTop + plotH - (clamped / 100) * plotH;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    plotSeries(state.history.ram, "#f59e0b", 1.6);
    plotSeries(state.history.cpu, "#10b981", 1.8);
    plotSeries(state.history.vram, "#a855f7", 2.0);
    plotSeries(state.history.gpu, "#00d4ff", 2.2);
  }

  // ---------- WebSocket com Reconexão Automática ----------
  function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss" : "ws";
    const wsUrl = `${protocol}://${window.location.host}/ws`;
    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        handleWsMessage(msg);
      } catch (_e) {
        // ignora payload malformado
      }
    };

    ws.onclose = () => {
      el.dotTelemetry.className = "dot dot-danger";
      el.valTelemetrySource.textContent = "Reconectando...";
      setTimeout(connectWebSocket, 1500);
    };
  }

  function handleWsMessage(msg) {
    switch (msg.type) {
      case "telemetry":
        updateTelemetryUI(msg.data);
        break;

      case "benchmark_started":
        setRunningUI(true);
        state.runs = [];
        state.warmAverage = null;
        state.lastReportSummary = null;
        renderResultsTable();
        updateExportButtons();
        el.streamOutput.textContent = "";
        el.progressFill.style.width = "4%";
        el.streamPhaseBadge.textContent = "Iniciando";
        updateSpilloverCard(false, "Analisando bateria...");
        break;

      case "benchmark_progress": {
        el.progressLabel.textContent = msg.message || "Executando...";
        el.streamPhaseBadge.textContent = msg.phase ? msg.phase.toUpperCase() : "Em execução";
        if (msg.clear_stream) {
          el.streamOutput.textContent = "";
          el.streamLiveStats.textContent = "0 chunks · 0,0s";
        }
        if (typeof msg.step === "number" && typeof msg.total_steps === "number" && msg.total_steps > 0) {
          const pct = Math.min(95, Math.round((msg.step / (msg.total_steps + 0.5)) * 100));
          el.progressFill.style.width = `${Math.max(8, pct)}%`;
        }
        break;
      }

      case "token_chunk":
        el.streamOutput.textContent += msg.text || "";
        el.streamOutput.scrollTop = el.streamOutput.scrollHeight;
        el.streamLiveStats.textContent = `${msg.chunks} chunks · ${fmtNum(msg.elapsed_s, 1)}s`;
        break;

      case "run_completed":
        if (msg.run) {
          state.runs.push(msg.run);
          if (msg.run.phase !== "baseline") {
            el.kpiTps.textContent = fmtNum(msg.run.tokens_per_second, 2);
            el.kpiTokenSource.textContent = msg.run.token_source || "Chunks";
            el.kpiTtft.textContent = fmtNum(msg.run.ttft_ms, 1);
            updateSpilloverCard(msg.run.spillover, msg.run.spillover_reason);
          }
          renderResultsTable();
        }
        break;

      case "benchmark_completed":
        setRunningUI(false);
        el.progressFill.style.width = "100%";
        el.progressLabel.textContent = "Bateria concluída com sucesso!";
        el.streamPhaseBadge.textContent = "Concluído";
        if (msg.report) {
          state.lastReportSummary = msg.report;
          state.runs = msg.report.runs || state.runs;
          state.warmAverage = msg.report.warm_average || null;
          if (state.warmAverage) {
            el.kpiTps.textContent = fmtNum(state.warmAverage.tokens_per_second, 2);
            el.kpiTokenSource.textContent = "Média Warm";
            el.kpiTtft.textContent = fmtNum(state.warmAverage.ttft_ms, 1);
            updateSpilloverCard(state.warmAverage.spillover, state.warmAverage.spillover_reason);
          }
          const meta = msg.report.metadata || {};
          el.resultsSummaryMeta.textContent =
            `Modelo: ${meta.model_id || "—"} | Quant: ${meta.quantization || "—"} | ` +
            `GPU: ${meta.gpu_name || "—"} | SO: ${meta.os_detail || "—"}`;
          renderResultsTable();
          updateExportButtons();
        }
        showToast("Bateria finalizada! Resultados prontos para exportação.");
        break;

      case "benchmark_aborted":
        setRunningUI(false);
        el.progressLabel.textContent = msg.message || "Execução abortada.";
        el.streamPhaseBadge.textContent = "Abortado";
        showToast("Execução abortada pelo usuário.");
        break;

      case "benchmark_error":
        setRunningUI(false);
        el.progressLabel.textContent = "Erro durante execução.";
        el.streamPhaseBadge.textContent = "Erro";
        showAlert(msg.message || "Erro desconhecido ao executar benchmark.", true);
        break;
    }
  }

  function updateSpilloverCard(detected, reason) {
    el.cardSpillover.classList.toggle("spillover-alert", Boolean(detected));
    el.kpiSpilloverVal.textContent = detected ? "SIM (Alerta)" : "Normal";
    el.kpiSpilloverReason.textContent = reason || "Sem spillover detectado";
    el.kpiSpilloverReason.title = reason || "";
  }

  // ---------- Renderização da Tabela ----------
  function renderRunRow(r, rowClass = "") {
    const tokensText =
      r.tokens_generated !== null && r.tokens_generated !== undefined
        ? `${fmtNum(r.tokens_generated, r.phase === "warm_avg" ? 1 : 0)} (${r.token_source || "—"})`
        : "—";

    const spilloverHtml =
      r.phase === "baseline"
        ? `<span class="pill-spill-ok">Ref.</span>`
        : r.spillover
        ? `<span class="pill-spill-yes" title="${escapeHtml(r.spillover_reason || "")}">Sim</span>`
        : `<span class="pill-spill-ok" title="${escapeHtml(r.spillover_reason || "")}">Não</span>`;

    return `
      <tr class="${rowClass}">
        <td>${escapeHtml(r.label || r.phase)}</td>
        <td>${fmtNum(r.tokens_per_second, 2)}</td>
        <td>${fmtNum(r.ttft_ms, 1)}</td>
        <td>${fmtNum(r.decode_time_s, 3)}</td>
        <td>${fmtNum(r.total_time_s, 3)}</td>
        <td>${escapeHtml(tokensText)}</td>
        <td>${fmtNum(r.vram_peak_gb, 2)}</td>
        <td>${fmtNum(r.ram_peak_gb, 2)}</td>
        <td>${fmtNum(r.gpu_max_percent, 1)}</td>
        <td>${fmtNum(r.gpu_max_temp_c, 1)}</td>
        <td>${spilloverHtml}</td>
      </tr>
    `;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderResultsTable() {
    if (!state.runs.length) {
      el.resultsTbody.innerHTML =
        '<tr class="empty-row"><td colspan="11">Nenhuma execução registrada nesta sessão.</td></tr>';
      return;
    }

    const rowsHtml = state.runs.map((r) => {
      let cls = "";
      if (r.phase === "baseline") cls = "row-baseline";
      else if (r.phase === "cold") cls = "row-cold";
      return renderRunRow(r, cls);
    });

    if (state.warmAverage) {
      rowsHtml.push(renderRunRow(state.warmAverage, "row-warm-avg"));
    }

    el.resultsTbody.innerHTML = rowsHtml.join("");
  }

  function updateExportButtons() {
    const hasResults = Boolean(state.lastReportSummary && state.runs.length > 0);
    el.btnCopyTsv.disabled = !hasResults;
    el.btnExportCsv.disabled = !hasResults;
    el.btnExportJson.disabled = !hasResults;
  }

  // ---------- Ações de Execução ----------
  function buildConfig(mode) {
    return {
      api_url: el.inputApiUrl.value.trim(),
      lhm_url: el.inputLhmUrl.value.trim(),
      model_id: state.detectedModel,
      mode,
      prompt: el.inputPrompt.value,
      system_prompt: el.inputSystemPrompt.value,
      temperature: Number(el.inputTemp.value) || 0.0,
      max_tokens: Number(el.inputMaxTokens.value) || 512,
      seed: Number(el.inputSeed.value) || 42,
      top_p: Number(el.inputTopP.value) || 1.0,
      pause_seconds: Number(el.inputPause.value) >= 0 ? Number(el.inputPause.value) : 3.0,
      member_name: el.inputMember.value.trim(),
      quantization: el.inputQuant.value.trim(),
      context_length: el.inputCtx.value.trim(),
    };
  }

  async function startExecution(mode) {
    hideAlert();
    const payload = buildConfig(mode);
    if (!payload.prompt.trim()) {
      showAlert("O prompt oficial não pode estar vazio.", true);
      return;
    }

    try {
      const resp = await fetch("/api/benchmark/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) {
        showAlert(data.detail || "Não foi possível iniciar o benchmark.", true);
        return;
      }
      setRunningUI(true);
    } catch (err) {
      showAlert("Erro de comunicação com o backend local (localhost:8000).", true);
    }
  }

  async function abortExecution() {
    try {
      await fetch("/api/benchmark/abort", { method: "POST" });
    } catch (_e) {
      // ignora
    }
  }

  async function applyLhmUrl() {
    const url = el.inputLhmUrl.value.trim();
    try {
      const resp = await fetch("/api/telemetry/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lhm_url: url }),
      });
      const data = await resp.json();
      if (data.sample) {
        updateTelemetryUI(data.sample);
        showToast("URL do LibreHardwareMonitor atualizada.");
      }
    } catch (_e) {
      showAlert("Falha ao atualizar URL do LibreHardwareMonitor.", true);
    }
  }

  // ---------- Exportações (TSV, CSV, JSON) ----------
  function copyTsvLine() {
    if (!state.lastReportSummary) return;
    const meta = state.lastReportSummary.metadata || {};
    const target =
      state.warmAverage ||
      state.runs.find((r) => r.phase !== "baseline") ||
      {};

    const cols = [
      meta.member_name || "Sem nome",
      meta.os_detail || "",
      meta.gpu_name || "",
      meta.model_id || "",
      meta.quantization || "",
      meta.context_length || "",
      fmtNum(target.tokens_per_second, 2, ""),
      fmtNum(target.ttft_ms, 1, ""),
      fmtNum(target.total_time_s, 3, ""),
      fmtNum(target.vram_peak_gb, 2, ""),
      fmtNum(target.ram_peak_gb, 2, ""),
      fmtNum(target.gpu_max_percent, 1, ""),
      fmtNum(target.gpu_max_temp_c, 1, ""),
      target.spillover ? "Sim" : "Não",
    ];
    const tsv = cols.join("\t");

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(tsv).then(
        () => showToast("Linha TSV (Média Warm) copiada! Cole com Ctrl+V na planilha."),
        () => fallbackCopy(tsv)
      );
    } else {
      fallbackCopy(tsv);
    }
  }

  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    document.body.removeChild(ta);
    showToast("Linha TSV copiada para a área de transferência!");
  }

  function downloadFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function exportCsv() {
    if (!state.lastReportSummary) return;
    const meta = state.lastReportSummary.metadata || {};
    const rows = [...state.runs];
    if (state.warmAverage) rows.push(state.warmAverage);

    const headers = [
      "Integrante",
      "SO",
      "GPU",
      "Modelo",
      "Quantizacao",
      "Contexto",
      "Fase",
      "Tokens_por_s",
      "TTFT_ms",
      "Decode_s",
      "Tempo_Total_s",
      "Tokens_Gerados",
      "Origem_Tokens",
      "Pico_VRAM_GB",
      "Pico_RAM_GB",
      "GPU_Max_Pct",
      "Temp_Max_GPU_C",
      "Spillover",
      "Motivo_Spillover",
    ];

    const esc = (v) => {
      const s = v === null || v === undefined ? "" : String(v);
      return /[",;\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };

    const lines = [headers.join(",")];
    for (const r of rows) {
      lines.push(
        [
          meta.member_name || "",
          meta.os_detail || "",
          meta.gpu_name || "",
          meta.model_id || "",
          meta.quantization || "",
          meta.context_length || "",
          r.label || r.phase,
          r.tokens_per_second ?? "",
          r.ttft_ms ?? "",
          r.decode_time_s ?? "",
          r.total_time_s ?? "",
          r.tokens_generated ?? "",
          r.token_source ?? "",
          r.vram_peak_gb ?? "",
          r.ram_peak_gb ?? "",
          r.gpu_max_percent ?? "",
          r.gpu_max_temp_c ?? "",
          r.spillover ? "Sim" : "Nao",
          r.spillover_reason || "",
        ]
          .map(esc)
          .join(",")
      );
    }

    const safeMember = (meta.member_name || "benchmark").replace(/[^a-zA-Z0-9_-]/g, "_");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    downloadFile(`benchmark_${safeMember}_${stamp}.csv`, lines.join("\n"), "text/csv;charset=utf-8");
    showToast("Arquivo CSV exportado.");
  }

  async function exportJson() {
    try {
      const resp = await fetch("/api/benchmark/last-report");
      if (!resp.ok) {
        showAlert("Relatório completo indisponível no servidor.", true);
        return;
      }
      const fullReport = await resp.json();
      const safeMember = (fullReport.metadata?.member_name || "benchmark").replace(
        /[^a-zA-Z0-9_-]/g,
        "_"
      );
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      downloadFile(
        `benchmark_${safeMember}_${stamp}.json`,
        JSON.stringify(fullReport, null, 2),
        "application/json;charset=utf-8"
      );
      showToast("Log completo JSON (com série temporal) exportado.");
    } catch (_e) {
      showAlert("Falha ao baixar o JSON completo do servidor.", true);
    }
  }

  // ---------- Event Listeners ----------
  el.btnCloseAlert.addEventListener("click", hideAlert);
  el.btnRestoreDefaults.addEventListener("click", restoreDefaults);
  el.btnCheckApi.addEventListener("click", () => checkApiStatus());
  el.btnAutodetect.addEventListener("click", autoDetectApi);
  el.btnPort1235.addEventListener("click", () => {
    el.inputApiUrl.value = "http://localhost:1235/v1";
    updatePortChips();
    checkApiStatus("http://localhost:1235/v1");
  });
  el.btnPort1234.addEventListener("click", () => {
    el.inputApiUrl.value = "http://localhost:1234/v1";
    updatePortChips();
    checkApiStatus("http://localhost:1234/v1");
  });
  el.inputApiUrl.addEventListener("input", updatePortChips);
  el.btnApplyLhm.addEventListener("click", applyLhmUrl);

  el.btnStartBattery.addEventListener("click", () => startExecution("battery"));
  el.btnStartQuick.addEventListener("click", () => startExecution("quick"));
  el.btnAbort.addEventListener("click", abortExecution);

  el.btnCopyTsv.addEventListener("click", copyTsvLine);
  el.btnExportCsv.addEventListener("click", exportCsv);
  el.btnExportJson.addEventListener("click", exportJson);

  window.addEventListener("resize", drawChart);

  // ---------- Inicialização ----------
  async function init() {
    await loadDefaults();
    connectWebSocket();
    await autoDetectApi();
    drawChart();
  }

  init();
})();
