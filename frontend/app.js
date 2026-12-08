/* ==========================================================================
   LLM Benchmark Studio (ARQC) — Frontend JS Puro (100% Offline)
   WebSocket telemetria 300ms + Gráfico Canvas nativo + Seletor Dinâmico
   ========================================================================== */

(() => {
  "use strict";

  const MAX_HISTORY = 200; // ~60 segundos a 300ms
  const LS_MEMBER_KEY = "llm_bench_member_name";
  const LS_MODEL_KEY = "llm_bench_selected_model";
  const LS_CTX_KEY = "llm_bench_context_length";
  const LS_BASE_CTX_KEY = "llm_bench_base_context";
  const LS_BASE_TOKENS_KEY = "llm_bench_base_max_tokens";
  const LS_QUANT_PRESET_KEY = "llm_bench_quant_preset";
  const LS_QUANT_CUSTOM_KEY = "llm_bench_quant_custom";
  const LS_THINK_KEY = "llm_bench_think_mode";
  const LS_CONV_KEY = "llm_bench_tipo_conversa";
  const LS_GPU_MODE_KEY = "llm_bench_gpu_mode";
  const LS_AUTO_RELOAD_HW_KEY = "llm_bench_auto_reload_hw";
  const LS_SAMPLING_KEY = "llm_bench_sampling_ms";

  const state = {
    defaults: null,
    ws: null,
    isRunning: false,
    apiConnected: false,
    apiUrl: "http://localhost:1235/v1",
    availableModels: [],
    selectedModel: null,
    modoThink: "desativado",
    tipoConversa: "curta",
    gpuMode: "gpu",
    hardwareModeDirty: false,
    isReloadingHardware: false,
    baseContext: 8192,
    baseMaxTokens: 4096,
    waitingFirstToken: false,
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

    memberFieldWrap: document.getElementById("member-field-wrap"),
    memberHint: document.getElementById("member-hint"),
    inputMember: document.getElementById("input-member"),

    selectModel: document.getElementById("select-model"),
    modelCountHint: document.getElementById("model-count-hint"),
    btnRefreshModels: document.getElementById("btn-refresh-models"),
    iconRefreshModels: document.getElementById("icon-refresh-models"),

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

    selectQuant: document.getElementById("select-quant"),
    inputQuantCustom: document.getElementById("input-quant-custom"),
    inputCtx: document.getElementById("input-ctx"),

    btnHwGpu: document.getElementById("btn-hw-gpu"),
    btnHwCpu: document.getElementById("btn-hw-cpu"),
    hwModeHint: document.getElementById("hw-mode-hint"),
    btnReloadHardware: document.getElementById("btn-reload-hardware"),
    iconReloadHardware: document.getElementById("icon-reload-hardware"),
    chkAutoReloadHw: document.getElementById("chk-auto-reload-hw"),
    hwReloadStatus: document.getElementById("hw-reload-status"),

    btnThinkOff: document.getElementById("btn-think-off"),
    btnThinkOn: document.getElementById("btn-think-on"),
    thinkModeHint: document.getElementById("think-mode-hint"),

    btnConvCurta: document.getElementById("btn-conv-curta"),
    btnConvLonga: document.getElementById("btn-conv-longa"),
    convScaleHint: document.getElementById("conv-scale-hint"),
    promptWordCount: document.getElementById("prompt-word-count"),

    inputPrompt: document.getElementById("input-prompt"),
    inputSystemPrompt: document.getElementById("input-system-prompt"),
    btnRestoreDefaults: document.getElementById("btn-restore-defaults"),
    inputTemp: document.getElementById("input-temp"),
    inputMaxTokens: document.getElementById("input-max-tokens"),
    inputSeed: document.getElementById("input-seed"),
    inputTopP: document.getElementById("input-top-p"),
    inputPause: document.getElementById("input-pause"),
    selectSamplingMs: document.getElementById("select-sampling-ms"),

    btnStartBattery: document.getElementById("btn-start-battery"),
    btnStartQuick: document.getElementById("btn-start-quick"),
    btnAbort: document.getElementById("btn-abort"),

    canvas: document.getElementById("telemetry-canvas"),
    streamPhaseBadge: document.getElementById("stream-phase-badge"),
    streamLiveStats: document.getElementById("stream-live-stats"),
    progressFill: document.getElementById("progress-fill"),
    progressLabel: document.getElementById("progress-label"),
    thinkIgnoredNotice: document.getElementById("think-ignored-notice"),
    streamOutput: document.getElementById("stream-output"),

    resultsTbody: document.getElementById("results-tbody"),
    resultsSummaryMeta: document.getElementById("results-summary-meta"),
    cpuGpuMismatchNotice: document.getElementById("cpu-gpu-mismatch-notice"),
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
    el.selectModel.disabled = running || !state.availableModels.length;
    el.btnRefreshModels.disabled = running;
    el.btnHwGpu.disabled = running || state.isReloadingHardware;
    el.btnHwCpu.disabled = running || state.isReloadingHardware;
    el.btnReloadHardware.disabled = running || state.isReloadingHardware;
    el.btnThinkOff.disabled = running;
    el.btnThinkOn.disabled = running;
    el.btnConvCurta.disabled = running;
    el.btnConvLonga.disabled = running;
    el.streamPhaseBadge.classList.toggle("running", running);
    if (!running) {
      state.waitingFirstToken = false;
      el.streamPhaseBadge.textContent = "Concluído / Ocioso";
    }
  }

  // ---------- Helpers de Quantização, Think e Conversa Curta/Longa ----------
  function getSelectedQuantization() {
    if (el.selectQuant.value === "__custom__") {
      return el.inputQuantCustom.value.trim() || "Outra";
    }
    return el.selectQuant.value || "4 bits (Q4_K_M)";
  }

  function updateQuantCustomVisibility() {
    const isCustom = el.selectQuant.value === "__custom__";
    el.inputQuantCustom.classList.toggle("hidden", !isCustom);
  }

  function updatePromptWordCount() {
    const text = (el.inputPrompt.value || "").trim();
    const words = text ? text.split(/\s+/).length : 0;
    el.promptWordCount.textContent = words ? `(${words.toLocaleString("pt-BR")} palavras)` : "";
  }

  function updateScaleHint() {
    const ctx = el.inputCtx.value.trim() || String(state.baseContext);
    const maxTok = el.inputMaxTokens.value.trim() || String(state.baseMaxTokens);
    const suffix = state.tipoConversa === "longa" ? " (2×)" : "";
    el.convScaleHint.textContent = `Contexto ${ctx} · Limite ${maxTok}${suffix}`;
  }

  function showHwReloadStatus(text, tone = "neutral") {
    if (!text) {
      el.hwReloadStatus.classList.add("hidden");
      el.hwReloadStatus.textContent = "";
      return;
    }
    el.hwReloadStatus.textContent = text;
    el.hwReloadStatus.classList.remove("hidden", "status-ok", "status-warn");
    if (tone === "ok") el.hwReloadStatus.classList.add("status-ok");
    else if (tone === "warn") el.hwReloadStatus.classList.add("status-warn");
  }

  function setGpuMode(mode, { persist = true, markDirty = true } = {}) {
    const next = mode === "cpu" ? "cpu" : "gpu";
    const changed = next !== state.gpuMode;
    state.gpuMode = next;
    el.btnHwGpu.classList.toggle("active", next === "gpu");
    el.btnHwCpu.classList.toggle("active", next === "cpu");
    el.hwModeHint.textContent =
      next === "cpu" ? "GPU Offload: 0 (Só CPU)" : "GPU Offload: Max";

    if (persist) {
      try {
        localStorage.setItem(LS_GPU_MODE_KEY, next);
      } catch (_e) {
        // ignora
      }
    }

    if (markDirty && changed) {
      state.hardwareModeDirty = true;
      const modeLabel = next === "cpu" ? "Só CPU (GPU Offload 0)" : "GPU Ligada (GPU Offload Max)";
      showHwReloadStatus(
        `Modo alterado para ${modeLabel}. Clique em "Aplicar e Recarregar Modelo" antes de iniciar.`,
        "neutral"
      );
    }
  }

  async function reloadHardwareModel() {
    const chosenModel = el.selectModel.value || state.selectedModel || "";
    if (!chosenModel) {
      showHwReloadStatus("Selecione um modelo antes de aplicar o modo de hardware.", "warn");
      return { ok: false, auto_reload: false };
    }

    state.isReloadingHardware = true;
    el.iconReloadHardware.classList.add("spinning");
    el.btnReloadHardware.disabled = true;
    el.btnHwGpu.disabled = true;
    el.btnHwCpu.disabled = true;
    el.btnStartBattery.disabled = true;
    el.btnStartQuick.disabled = true;

    const targetLabel = state.gpuMode === "cpu" ? "Só CPU (--gpu off)" : "GPU Ligada (--gpu max)";
    showHwReloadStatus(
      `Descarregando modelo atual e recarregando "${chosenModel}" em modo ${targetLabel}...`,
      "neutral"
    );

    try {
      const resp = await fetch("/api/model/reload-hardware", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: chosenModel,
          gpu_mode: state.gpuMode,
          context_length: el.inputCtx.value.trim() || "8192",
        }),
      });
      const data = await resp.json();

      if (resp.ok && data.auto_reload && data.ok) {
        state.hardwareModeDirty = false;
        showHwReloadStatus(data.message || "Modelo recarregado com sucesso!", "ok");
        showToast(`Modelo recarregado em modo ${data.modo_hardware || "Hardware"}!`);
        await fetchModels();
        return data;
      }

      const combinedMsg = [data.message || data.detail, data.manual_instructions]
        .filter(Boolean)
        .join(" ");
      showHwReloadStatus(
        combinedMsg ||
          "Recarga automática indisponível. Ejete o modelo no LM Studio, ajuste o GPU Offload manualmente e recarregue.",
        "warn"
      );
      return data;
    } catch (_err) {
      showHwReloadStatus(
        "Erro de comunicação ao tentar recarregar o modelo. Ajuste o GPU Offload manualmente no LM Studio.",
        "warn"
      );
      return { ok: false, auto_reload: false };
    } finally {
      state.isReloadingHardware = false;
      el.iconReloadHardware.classList.remove("spinning");
      el.btnReloadHardware.disabled = state.isRunning;
      el.btnHwGpu.disabled = state.isRunning;
      el.btnHwCpu.disabled = state.isRunning;
      el.btnStartBattery.disabled = state.isRunning;
      el.btnStartQuick.disabled = state.isRunning;
    }
  }

  function setModoThink(mode, persist = true) {
    state.modoThink = mode === "ativado" ? "ativado" : "desativado";
    el.btnThinkOff.classList.toggle("active", state.modoThink === "desativado");
    el.btnThinkOn.classList.toggle("active", state.modoThink === "ativado");
    el.thinkModeHint.textContent =
      state.modoThink === "ativado" ? "Raciocínio ativado" : "Resposta direta";
    if (persist) {
      try {
        localStorage.setItem(LS_THINK_KEY, state.modoThink);
      } catch (_e) {
        // ignora
      }
    }
  }

  function setTipoConversa(tipo, { swapPrompt = true, persist = true } = {}) {
    const nextTipo = tipo === "longa" ? "longa" : "curta";
    const prevTipo = state.tipoConversa;

    // Antes de sair de "curta", salva os valores base atuais
    if (prevTipo === "curta" && nextTipo === "longa") {
      const curCtx = parseInt(el.inputCtx.value, 10);
      const curTok = parseInt(el.inputMaxTokens.value, 10);
      if (Number.isFinite(curCtx) && curCtx > 0) state.baseContext = curCtx;
      if (Number.isFinite(curTok) && curTok > 0) state.baseMaxTokens = curTok;
      try {
        localStorage.setItem(LS_BASE_CTX_KEY, String(state.baseContext));
        localStorage.setItem(LS_BASE_TOKENS_KEY, String(state.baseMaxTokens));
      } catch (_e) {
        // ignora
      }
    }

    state.tipoConversa = nextTipo;
    el.btnConvCurta.classList.toggle("active", nextTipo === "curta");
    el.btnConvLonga.classList.toggle("active", nextTipo === "longa");

    if (nextTipo === "longa") {
      el.inputCtx.value = String(state.baseContext * 2);
      el.inputMaxTokens.value = String(state.baseMaxTokens * 2);
    } else {
      el.inputCtx.value = String(state.baseContext);
      el.inputMaxTokens.value = String(state.baseMaxTokens);
    }

    if (swapPrompt && state.defaults) {
      el.inputPrompt.value =
        nextTipo === "longa"
          ? state.defaults.prompt_longa || state.defaults.prompt
          : state.defaults.prompt_curta || state.defaults.prompt;
    }

    updatePromptWordCount();
    updateScaleHint();

    if (persist) {
      try {
        localStorage.setItem(LS_CONV_KEY, nextTipo);
        localStorage.setItem(LS_CTX_KEY, el.inputCtx.value);
      } catch (_e) {
        // ignora
      }
    }
  }

  // ---------- Persistência do Nome do Integrante, Contexto, Quantização, Think e Amostragem ----------
  function updateMemberHighlight() {
    const val = el.inputMember.value.trim();
    const isEmpty = val.length === 0;
    el.memberFieldWrap.classList.toggle("member-empty", isEmpty);
    el.memberHint.classList.toggle("filled", !isEmpty);
  }

  function initLocalPersistence() {
    try {
      const savedMember = localStorage.getItem(LS_MEMBER_KEY);
      if (savedMember) el.inputMember.value = savedMember;

      const savedBaseCtx = parseInt(localStorage.getItem(LS_BASE_CTX_KEY) || "", 10);
      if (Number.isFinite(savedBaseCtx) && savedBaseCtx > 0) {
        state.baseContext = savedBaseCtx;
      } else {
        const legacyCtx = parseInt(localStorage.getItem(LS_CTX_KEY) || "", 10);
        if (Number.isFinite(legacyCtx) && legacyCtx > 0) {
          state.baseContext = legacyCtx;
        }
      }

      const savedBaseTok = parseInt(localStorage.getItem(LS_BASE_TOKENS_KEY) || "", 10);
      if (Number.isFinite(savedBaseTok) && savedBaseTok >= 16) {
        state.baseMaxTokens = savedBaseTok;
      }

      const savedQuantPreset = localStorage.getItem(LS_QUANT_PRESET_KEY);
      if (
        savedQuantPreset &&
        ["4 bits (Q4_K_M)", "8 bits (Q8_0)", "__custom__"].includes(savedQuantPreset)
      ) {
        el.selectQuant.value = savedQuantPreset;
      }
      const savedQuantCustom = localStorage.getItem(LS_QUANT_CUSTOM_KEY);
      if (savedQuantCustom) el.inputQuantCustom.value = savedQuantCustom;

      const savedThink = localStorage.getItem(LS_THINK_KEY);
      setModoThink(savedThink || "desativado", false);

      const savedGpuMode = localStorage.getItem(LS_GPU_MODE_KEY);
      setGpuMode(savedGpuMode || "gpu", { persist: false, markDirty: false });

      const savedAutoReload = localStorage.getItem(LS_AUTO_RELOAD_HW_KEY);
      el.chkAutoReloadHw.checked = savedAutoReload === "1";

      const savedConv = localStorage.getItem(LS_CONV_KEY);
      state.tipoConversa = savedConv === "longa" ? "longa" : "curta";

      const savedSampling = localStorage.getItem(LS_SAMPLING_KEY);
      if (savedSampling && ["300", "500", "1000"].includes(savedSampling)) {
        el.selectSamplingMs.value = savedSampling;
      }
    } catch (_e) {
      state.baseContext = 8192;
      state.baseMaxTokens = 4096;
      setModoThink("desativado", false);
    }

    updateQuantCustomVisibility();
    updateMemberHighlight();
    setTipoConversa(state.tipoConversa, { swapPrompt: false, persist: false });

    el.inputMember.addEventListener("input", () => {
      updateMemberHighlight();
      try {
        localStorage.setItem(LS_MEMBER_KEY, el.inputMember.value.trim());
      } catch (_e) {
        // ignora
      }
    });

    el.selectQuant.addEventListener("change", () => {
      updateQuantCustomVisibility();
      try {
        localStorage.setItem(LS_QUANT_PRESET_KEY, el.selectQuant.value);
      } catch (_e) {
        // ignora
      }
      if (el.selectQuant.value === "__custom__") {
        el.inputQuantCustom.focus();
      }
    });

    el.inputQuantCustom.addEventListener("input", () => {
      try {
        localStorage.setItem(LS_QUANT_CUSTOM_KEY, el.inputQuantCustom.value.trim());
      } catch (_e) {
        // ignora
      }
    });

    el.inputCtx.addEventListener("input", () => {
      const parsed = parseInt(el.inputCtx.value, 10);
      if (state.tipoConversa === "curta" && Number.isFinite(parsed) && parsed > 0) {
        state.baseContext = parsed;
        try {
          localStorage.setItem(LS_BASE_CTX_KEY, String(parsed));
        } catch (_e) {
          // ignora
        }
      }
      try {
        localStorage.setItem(LS_CTX_KEY, el.inputCtx.value.trim());
      } catch (_e) {
        // ignora
      }
      updateScaleHint();
    });

    el.inputMaxTokens.addEventListener("input", () => {
      const parsed = parseInt(el.inputMaxTokens.value, 10);
      if (state.tipoConversa === "curta" && Number.isFinite(parsed) && parsed >= 16) {
        state.baseMaxTokens = parsed;
        try {
          localStorage.setItem(LS_BASE_TOKENS_KEY, String(parsed));
        } catch (_e) {
          // ignora
        }
      }
      updateScaleHint();
    });

    el.inputPrompt.addEventListener("input", updatePromptWordCount);

    el.chkAutoReloadHw.addEventListener("change", () => {
      try {
        localStorage.setItem(LS_AUTO_RELOAD_HW_KEY, el.chkAutoReloadHw.checked ? "1" : "0");
      } catch (_e) {
        // ignora
      }
    });

    el.selectSamplingMs.addEventListener("change", async () => {
      const ms = Number(el.selectSamplingMs.value) || 300;
      try {
        localStorage.setItem(LS_SAMPLING_KEY, String(ms));
      } catch (_e) {
        // ignora
      }
      try {
        await fetch("/api/telemetry/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sampling_interval_ms: ms }),
        });
      } catch (_e) {
        // ignora
      }
    });
  }

  // ---------- Carregamento de Padrões ----------
  async function loadDefaults() {
    try {
      const resp = await fetch("/api/defaults");
      const data = await resp.json();
      state.defaults = data;
      el.inputApiUrl.value = data.api_url;
      el.inputLhmUrl.value = data.lhm_url;
      el.inputSystemPrompt.value = data.system_prompt;
      el.inputTemp.value = "0";
      el.inputSeed.value = data.seed;
      el.inputTopP.value = data.top_p;
      el.inputPause.value = data.pause_seconds;
      el.valOsDetail.textContent = data.os_detail || "Local";

      // Aplica prompt e escala correspondentes ao tipo de conversa ativo
      el.inputPrompt.value =
        state.tipoConversa === "longa"
          ? data.prompt_longa || data.prompt
          : data.prompt_curta || data.prompt;
      updatePromptWordCount();
      updateScaleHint();
      updatePortChips();
    } catch (_err) {
      showAlert("Falha ao carregar configurações padrão do servidor local.", true);
    }
  }

  function restoreDefaults() {
    if (!state.defaults) return;
    el.inputPrompt.value =
      state.tipoConversa === "longa"
        ? state.defaults.prompt_longa || state.defaults.prompt
        : state.defaults.prompt_curta || state.defaults.prompt;
    el.inputSystemPrompt.value = state.defaults.system_prompt;
    el.inputTemp.value = "0";
    el.inputSeed.value = state.defaults.seed;
    el.inputTopP.value = state.defaults.top_p;
    el.inputPause.value = state.defaults.pause_seconds;
    state.baseContext = parseInt(state.defaults.context_length || "8192", 10) || 8192;
    state.baseMaxTokens = Number(state.defaults.max_tokens) || 4096;
    if (state.tipoConversa === "longa") {
      el.inputCtx.value = String(state.baseContext * 2);
      el.inputMaxTokens.value = String(state.baseMaxTokens * 2);
    } else {
      el.inputCtx.value = String(state.baseContext);
      el.inputMaxTokens.value = String(state.baseMaxTokens);
    }
    try {
      localStorage.setItem(LS_BASE_CTX_KEY, String(state.baseContext));
      localStorage.setItem(LS_BASE_TOKENS_KEY, String(state.baseMaxTokens));
      localStorage.setItem(LS_CTX_KEY, el.inputCtx.value);
    } catch (_e) {
      // ignora
    }
    updatePromptWordCount();
    updateScaleHint();
    const modoLabel = state.tipoConversa === "longa" ? "Conversa Longa" : "Conversa Curta";
    showToast(`Prompt padrão (${modoLabel}) e parâmetros restaurados.`);
  }

  // ---------- Seletor Dinâmico de Modelos (GET /api/models) ----------
  function setRefreshLoading(loading) {
    el.iconRefreshModels.classList.toggle("spinning", loading);
    el.btnRefreshModels.disabled = loading || state.isRunning;
  }

  function updateApiBadge() {
    if (state.apiConnected && state.selectedModel) {
      el.dotApi.className = "dot dot-ok";
      const portMatch = (state.apiUrl || "").match(/:(\d+)/);
      const portLabel = portMatch ? `:${portMatch[1]}` : "";
      el.valApiStatus.textContent = `${portLabel} · ${state.selectedModel}`;
      el.valApiStatus.title = `${state.apiUrl} — Modelo selecionado: ${state.selectedModel}`;
    } else if (state.apiConnected && !state.selectedModel) {
      el.dotApi.className = "dot dot-warn";
      el.valApiStatus.textContent = "Conectado (Sem modelo)";
    } else {
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Desconectado";
    }
  }

  function populateModelDropdown(data) {
    const modelsInfo =
      Array.isArray(data.models_info) && data.models_info.length
        ? data.models_info
        : (data.models || []).map((id) => ({ id, loaded: null, state_label: "" }));

    state.availableModels = modelsInfo;
    el.selectModel.innerHTML = "";

    if (!data.connected) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Servidor local desconectado";
      el.selectModel.appendChild(opt);
      el.selectModel.disabled = true;
      state.selectedModel = null;
      el.modelCountHint.textContent = "Offline";
      updateApiBadge();
      return;
    }

    if (!modelsInfo.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Nenhum modelo encontrado na máquina";
      el.selectModel.appendChild(opt);
      el.selectModel.disabled = true;
      state.selectedModel = null;
      el.modelCountHint.textContent = "0 modelos";
      updateApiBadge();
      return;
    }

    for (const m of modelsInfo) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.state_label ? `${m.id}  (${m.state_label})` : m.id;
      el.selectModel.appendChild(opt);
    }

    // Restaura último modelo salvo no localStorage se ainda existir na lista
    let savedModel = null;
    try {
      savedModel = localStorage.getItem(LS_MODEL_KEY);
    } catch (_e) {
      // ignora
    }

    const ids = modelsInfo.map((m) => m.id);
    if (savedModel && ids.includes(savedModel)) {
      state.selectedModel = savedModel;
    } else if (state.selectedModel && ids.includes(state.selectedModel)) {
      // mantém seleção atual
    } else {
      state.selectedModel = data.model_id || ids[0];
    }

    el.selectModel.value = state.selectedModel;
    el.selectModel.disabled = state.isRunning;

    const total = modelsInfo.length;
    el.modelCountHint.textContent = total === 1 ? "1 modelo disponível" : `${total} modelos disponíveis`;

    try {
      if (state.selectedModel) {
        localStorage.setItem(LS_MODEL_KEY, state.selectedModel);
      }
    } catch (_e) {
      // ignora
    }

    updateApiBadge();
  }

  async function fetchModels(apiUrl, showSuccessToast = false) {
    const target = (apiUrl || el.inputApiUrl.value).trim();
    el.valApiStatus.textContent = "Verificando...";
    el.dotApi.className = "dot dot-warn";
    setRefreshLoading(true);

    try {
      const resp = await fetch(`/api/models?api_url=${encodeURIComponent(target)}`);
      const data = await resp.json();
      applyApiStatus(data);
      if (showSuccessToast && data.connected) {
        showToast(`${(data.models || []).length} modelo(s) atualizado(s).`);
      }
    } catch (_err) {
      state.apiConnected = false;
      state.selectedModel = null;
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Backend indisponível";
      el.modelCountHint.textContent = "Erro";
    } finally {
      setRefreshLoading(false);
    }
  }

  async function autoDetectApi() {
    el.valApiStatus.textContent = "Auto-detectando...";
    el.dotApi.className = "dot dot-warn";
    setRefreshLoading(true);
    try {
      const resp = await fetch("/api/llm/autodetect");
      const data = await resp.json();
      if (data.api_url) {
        el.inputApiUrl.value = data.api_url;
        updatePortChips();
      }
      applyApiStatus(data);
    } catch (_err) {
      el.dotApi.className = "dot dot-danger";
      el.valApiStatus.textContent = "Erro na detecção";
    } finally {
      setRefreshLoading(false);
    }
  }

  function applyApiStatus(data) {
    state.apiConnected = Boolean(data.connected);
    state.apiUrl = data.api_url || el.inputApiUrl.value.trim();
    populateModelDropdown(data);

    if (data.connected && state.selectedModel) {
      hideAlert();
    } else if (data.connected && !state.selectedModel) {
      showAlert(
        data.error || "Servidor local conectado, mas nenhum modelo de chat foi encontrado no Bionic / LM Studio.",
        false
      );
    } else {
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

    el.valOsDetail.textContent = sample.os_detail || sample.os_name || "Local";
    el.valTelemetrySource.textContent = sample.telemetry_source || "CPU+RAM";
    el.dotTelemetry.className = sample.gpu_available ? "dot dot-ok" : "dot dot-warn";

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

    const padLeft = 38;
    const padRight = 12;
    const padTop = 14;
    const padBottom = 18;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Fundo limpo combinando com a superfície inset
    ctx.fillStyle = "#0E131C";
    ctx.fillRect(0, 0, w, h);

    // Grade horizontal ultra-discreta neutra
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#64748B";
    ctx.font = '10px "Cascadia Code", Consolas, monospace';
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";

    for (let pct = 0; pct <= 100; pct += 25) {
      const y = padTop + plotH - (pct / 100) * plotH;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.stroke();
      ctx.fillText(`${pct}%`, padLeft - 8, y);
    }

    function plotSeries(values, color, lineWidth = 2) {
      if (!values.length) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.lineJoin = "round";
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

    plotSeries(state.history.ram, "#F59E0B", 1.6);
    plotSeries(state.history.cpu, "#10B981", 1.8);
    plotSeries(state.history.vram, "#A855F7", 2.0);
    plotSeries(state.history.gpu, "#38BDF8", 2.1);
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
        el.thinkIgnoredNotice.classList.add("hidden");
        el.cpuGpuMismatchNotice.classList.add("hidden");
        renderResultsTable();
        updateExportButtons();
        el.streamOutput.textContent = "Aguardando modelo carregar e iniciar geração...";
        el.progressFill.style.width = "4%";
        el.streamPhaseBadge.textContent = "Iniciando";
        updateSpilloverCard(false, "Analisando bateria...");
        break;

      case "benchmark_progress": {
        el.progressLabel.textContent = msg.message || "Executando...";
        el.streamPhaseBadge.textContent = msg.phase ? msg.phase.toUpperCase() : "Em execução";
        if (msg.clear_stream) {
          state.waitingFirstToken = Boolean(msg.waiting_first_token);
          el.streamOutput.textContent = state.waitingFirstToken
            ? "Aguardando modelo carregar e iniciar geração..."
            : "";
          el.streamLiveStats.textContent = "0 chunks · 0,0s";
        }
        if (typeof msg.step === "number" && typeof msg.total_steps === "number" && msg.total_steps > 0) {
          const pct = Math.min(95, Math.round((msg.step / (msg.total_steps + 0.5)) * 100));
          el.progressFill.style.width = `${Math.max(8, pct)}%`;
        }
        break;
      }

      case "token_chunk":
        if (state.waitingFirstToken) {
          state.waitingFirstToken = false;
          el.streamOutput.textContent = "";
          if (msg.label) {
            el.progressLabel.textContent = `Gerando resposta — ${msg.label}...`;
          }
        }
        el.streamOutput.textContent += msg.text || "";
        el.streamOutput.scrollTop = el.streamOutput.scrollHeight;
        el.streamLiveStats.textContent = `${msg.chunks} chunks · ${fmtNum(msg.elapsed_s, 1)}s`;
        break;

      case "run_completed":
        if (msg.run) {
          state.runs.push(msg.run);
          if (msg.run.think_ignored_warning) {
            el.thinkIgnoredNotice.classList.remove("hidden");
          }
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
          if (meta.think_ignored_warning) {
            el.thinkIgnoredNotice.classList.remove("hidden");
          }
          if (meta.cpu_mode_gpu_warning) {
            const detailSuffix = meta.cpu_mode_gpu_warning_detail
              ? ` (${meta.cpu_mode_gpu_warning_detail})`
              : "";
            el.cpuGpuMismatchNotice.textContent =
              (meta.cpu_mode_gpu_warning_message ||
                "Aviso: este teste foi marcado como Só CPU, mas a telemetria detectou uso ativo da GPU. Verifique se o GPU Offload está em 0 no LM Studio.") +
              detailSuffix;
            el.cpuGpuMismatchNotice.classList.remove("hidden");
          }
          const convLabel = meta.tipo_conversa === "longa" ? "Longa" : "Curta";
          const thinkLabel = meta.modo_think === "ativado" ? "Think ON" : "Think OFF";
          const hwLabel = meta.modo_hardware === "CPU" ? "Só CPU" : "GPU";
          el.resultsSummaryMeta.textContent =
            `Integrante: ${meta.member_name || "Sem nome"} · Modelo: ${meta.model_id || "—"} · ` +
            `${meta.quantization || "—"} · ${hwLabel} · ${convLabel} · ${thinkLabel}`;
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
    const chosenModel = el.selectModel.value || state.selectedModel || null;
    return {
      api_url: el.inputApiUrl.value.trim(),
      lhm_url: el.inputLhmUrl.value.trim(),
      model: chosenModel,
      model_id: chosenModel,
      mode,
      prompt: el.inputPrompt.value,
      system_prompt: el.inputSystemPrompt.value,
      temperature: 0.0,
      max_tokens: Number(el.inputMaxTokens.value) || 4096,
      seed: Number(el.inputSeed.value) || 42,
      top_p: Number(el.inputTopP.value) || 1.0,
      pause_seconds: Number(el.inputPause.value) >= 0 ? Number(el.inputPause.value) : 3.0,
      sampling_interval_ms: Number(el.selectSamplingMs.value) || 300,
      modo_think: state.modoThink,
      tipo_conversa: state.tipoConversa,
      gpu_mode: state.gpuMode,
      modo_hardware: state.gpuMode === "cpu" ? "CPU" : "GPU",
      member_name: el.inputMember.value.trim(),
      quantization: getSelectedQuantization(),
      context_length: el.inputCtx.value.trim() || "8192",
    };
  }

  async function startExecution(mode) {
    hideAlert();
    const payload = buildConfig(mode);
    if (!payload.prompt.trim()) {
      showAlert("O prompt oficial não pode estar vazio.", true);
      return;
    }
    if (!payload.model) {
      showAlert("Selecione um modelo instalado antes de iniciar o teste.", true);
      return;
    }

    // Se a opção de recarga automática estiver marcada e o modo GPU/CPU mudou, recarrega antes da bateria
    if (el.chkAutoReloadHw.checked && state.hardwareModeDirty) {
      const reloadRes = await reloadHardwareModel();
      if (!reloadRes || !reloadRes.auto_reload) {
        state.hardwareModeDirty = false;
        showToast(
          "Recarga automática indisponível — ajuste o GPU Offload manualmente e clique novamente para iniciar.",
          4500
        );
        return;
      }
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
    } catch (_err) {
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
      meta.modo_hardware || "GPU",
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

  async function exportCsv() {
    if (!state.lastReportSummary) return;
    try {
      const resp = await fetch("/api/benchmark/export/csv");
      if (!resp.ok) {
        showAlert("Relatório CSV indisponível no servidor.", true);
        return;
      }
      const csvText = await resp.text();
      const meta = state.lastReportSummary.metadata || {};
      const safeMember = (meta.member_name || "benchmark").replace(/[^a-zA-Z0-9_-]/g, "_");
      const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
      downloadFile(`benchmark_${safeMember}_${stamp}.csv`, csvText, "text/csv;charset=utf-8");
      showToast("Arquivo CSV completo (Cold resumo + Warm amostra a amostra) exportado.");
    } catch (_e) {
      showAlert("Falha ao baixar o CSV completo do servidor.", true);
    }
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
  el.btnHwGpu.addEventListener("click", () => setGpuMode("gpu"));
  el.btnHwCpu.addEventListener("click", () => setGpuMode("cpu"));
  el.btnReloadHardware.addEventListener("click", reloadHardwareModel);
  el.btnThinkOff.addEventListener("click", () => setModoThink("desativado"));
  el.btnThinkOn.addEventListener("click", () => setModoThink("ativado"));
  el.btnConvCurta.addEventListener("click", () => setTipoConversa("curta"));
  el.btnConvLonga.addEventListener("click", () => setTipoConversa("longa"));

  el.selectModel.addEventListener("change", () => {
    state.selectedModel = el.selectModel.value || null;
    try {
      if (state.selectedModel) {
        localStorage.setItem(LS_MODEL_KEY, state.selectedModel);
      }
    } catch (_e) {
      // ignora
    }
    updateApiBadge();
  });

  el.btnRefreshModels.addEventListener("click", () => fetchModels(undefined, true));
  el.btnCheckApi.addEventListener("click", () => fetchModels(undefined, true));
  el.btnAutodetect.addEventListener("click", autoDetectApi);
  el.btnPort1235.addEventListener("click", () => {
    el.inputApiUrl.value = "http://localhost:1235/v1";
    updatePortChips();
    fetchModels("http://localhost:1235/v1");
  });
  el.btnPort1234.addEventListener("click", () => {
    el.inputApiUrl.value = "http://localhost:1234/v1";
    updatePortChips();
    fetchModels("http://localhost:1234/v1");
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
    initLocalPersistence();
    await loadDefaults();
    connectWebSocket();
    await autoDetectApi();
    drawChart();
  }

  init();
})();
