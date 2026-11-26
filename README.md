# LLM Benchmark Studio — Telemetria & Inferência Local (ARQC)

Aplicação web local (**100% offline / Modo Avião**) e multiplataforma (**Windows** e **Ubuntu Linux**) criada para padronizar benchmarks de LLMs rodando localmente via API do **Bionic** (`:1235`) ou **LM Studio** (`:1234`).

Coleta métricas de inferência em streaming (**TTFT**, **Tempo de Decode**, **Tempo Total**, **Tokens/s**) e telemetria de hardware em tempo real a cada 300 ms (**CPU**, **RAM**, **GPU**, **VRAM dedicada**, **memória compartilhada D3D**, **temperaturas** e **detector automático de spillover VRAM → RAM**).

---

## Como Rodar em 3 Passos

### Windows (Bionic na porta `1235` + LibreHardwareMonitor (https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/releases/download/v0.9.6/LibreHardwareMonitor.NET.10.zip) na porta `8085`)

1. **Ligue a telemetria de GPU (LibreHardwareMonitor):**
   - Abra o **LibreHardwareMonitor** como Administrador (para ler sensores de GPU AMD/Intel/NVIDIA e temperatura de CPU).
   - No menu superior, clique em **`Options` → `Remote Web Server` → `Run`** (porta padrão **`8085`**, endpoint `http://localhost:8085/data.json`).
   > *Nota:* Se o LibreHardwareMonitor não estiver aberto, a aplicação tenta fallback para `nvidia-smi` (em GPUs NVIDIA) ou continua normalmente monitorando CPU + RAM.

2. **Ligue o servidor local de LLM:**
   - Abra o **Bionic** (ou **LM Studio**), carregue o modelo desejado e inicie o servidor local OpenAI-compatible:
     - **Bionic:** `http://localhost:1235/v1` (padrão da interface)
     - **LM Studio:** `http://localhost:1234/v1` (use o botão rápido `1234 (LM Studio)` ou `Auto-Detectar`)

3. **Execute o benchmark:**
   - Dê um duplo clique em **`rodar_windows.bat`** (ou rode `.\rodar_windows.bat` no terminal).
   - O script cria o ambiente virtual `.venv`, instala as dependências automaticamente e abre `http://localhost:8000` no navegador.

---

### Ubuntu Linux (LM Studio na porta `1234` + GPU NVIDIA RTX 4050)

1. **Verifique o Python e o driver NVIDIA:**
   ```bash
   sudo apt update && sudo apt install -y python3 python3-venv python3-pip
   nvidia-smi   # Deve exibir sua RTX 4050 (usado automaticamente pela telemetria)
   ```
   > *Nota:* Em máquinas Linux sem NVIDIA, o backend tenta ler sensores nativos em `/sys/class/drm` e `/sys/class/thermal` antes de cair para CPU + RAM.

2. **Ligue o servidor do LM Studio:**
   - Carregue o modelo no **LM Studio** e inicie o **Local Server** na porta **`1234`** (`http://localhost:1234/v1`).

3. **Execute o script de inicialização:**
   ```bash
   chmod +x rodar_linux.sh
   ./rodar_linux.sh
   ```
   - O painel abrirá em `http://localhost:8000` e detectará automaticamente a porta `1234` (caso `1235` não esteja ativa).

---

## Protocolo Padronizado (1 Cold + 3 Warm)

Para garantir comparabilidade justa entre os 4 computadores do time:

- **Requisições Stateless (sem histórico):** cada rodada envia apenas o `system_prompt` e o `prompt` oficial, sem acumular contexto entre execuções.
- **Parâmetros travados por padrão:** `temperature = 0.0`, `max_tokens = 512`, `seed = 42`, `top_p = 1.0`.
- **Sequência da Bateria:**
  1. **Baseline (2s):** captura média de RAM, VRAM, CPU, GPU e temperatura em repouso.
  2. **Run 1 — Cold (Aquecimento):** registrada separadamente.
  3. **Pausa de estabilização (padrão 3s)** entre rodadas.
  4. **Runs 2, 3 e 4 — Warm 1, Warm 2, Warm 3:** usadas para calcular automaticamente a **`MÉDIA WARM (2–4)`**.

### Detector Automático de Spillover (VRAM → RAM)

O sistema marca **Spillover = Sim** com alerta visual quando:
- **(a)** A VRAM dedicada atinge **`>= 90%`** da capacidade **e** a RAM do sistema sobe **`>= 0,5 GB`** acima do baseline; **OU**
- **(b)** O uso de memória compartilhada da GPU (`D3D Shared Memory Used`) ultrapassa **`1,0 GB`** (essencial para iGPUs como Ryzen 5700G e Intel Iris).

### Exportação de Resultados

- **Copiar Linha para Planilha (TSV):** copia os dados da `MÉDIA WARM (2–4)` separados por TAB prontos para `Ctrl+V` no Google Sheets ou Excel.
- **Exportar CSV:** baixa todas as rodadas (Baseline, Cold, Warm 1–3 e Média Warm).
- **Exportar JSON:** baixa o log completo incluindo a série temporal da telemetria coletada durante a bateria.

---

## Estrutura do Projeto

```text
llm-benchmark-arqc/
├── backend/
│   ├── main.py              # API FastAPI, WebSocket (300 ms) e orquestrador da bateria
│   ├── telemetry.py         # Telemetria multiplataforma (LHM, nvidia-smi, DRM, psutil, spillover)
│   └── lmstudio_client.py   # Cliente streaming SSE, cálculo de TTFT e tokens/s
├── frontend/
│   ├── index.html           # Dashboard 100% offline (sem CDNs)
│   ├── styles.css           # Tema engenharia (preto, azul-escuro e azul-ciano)
│   └── app.js               # WebSocket, gráfico nativo em Canvas e exportações
├── requirements.txt
├── rodar_windows.bat
├── rodar_linux.sh
└── README.md
```
