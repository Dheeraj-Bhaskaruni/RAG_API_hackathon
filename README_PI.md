# RAG Pi - Raspberry Pi 5 Document Q&A Server

Local RAG (Retrieval Augmented Generation) server for Raspberry Pi 5 with optional Hailo AI HAT+ 2 acceleration. Upload documents, ask questions, get cited answers. Serves as an API for any device on the same network (iPhone, Android, web apps).

## Features

- **Hybrid search**: CSV/XLSX get exact DataFrame queries, PDF/DOCX get semantic vector search
- **Multi-backend LLM**: Auto-detects Hailo GenAI, ollama, or falls back to llama-cpp-python CPU
- **Same API as Mac version**: Drop-in replacement, same endpoints
- **Session-only storage**: Data clears on restart, models stay cached
- **Network server**: Accessible from any device on the same WiFi
- **Auto-start**: systemd service for headless operation

## Hardware

| Component | Required | Optional |
|-----------|----------|----------|
| Raspberry Pi 5 | 8GB RAM | - |
| microSD / NVMe | 32GB+ | NVMe for faster model loading |
| Hailo AI HAT+ 2 | - | 26 TOPS accelerator for LLM |
| Ubuntu 24.04 | ARM64 | Raspberry Pi OS also works |

## Quick Start

### 1. Clone and setup

```bash
git clone https://github.com/yourusername/rag-app-pi.git
cd rag-app-pi
chmod +x setup.sh
./setup.sh
```

### 2. Start the server

```bash
source venv/bin/activate
python -m rag_pi.server
```

### 3. Use from any device

Open `http://<pi-ip>:7860` in a browser, or call the API:

```bash
# Upload a file
curl -X POST http://<pi-ip>:7860/api/upload -F "file=@schedule.csv"

# Ask a question
curl -X POST http://<pi-ip>:7860/api/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "When is Rohit working Thursday?"}'
```

## LLM Backends (Auto-Detected)

The server auto-detects the best available LLM backend at startup:

| Priority | Backend | How it works |
|----------|---------|-------------|
| 1 | **Hailo GenAI** | Checks localhost:8080 for Hailo server |
| 2 | **Ollama** | Checks localhost:11434 |
| 3 | **llama-cpp-python** | Downloads GGUF model, runs on CPU |

### Using Hailo AI HAT+ 2

```bash
# Install Hailo support (after setup.sh)
chmod +x setup_hailo.sh
./setup_hailo.sh

# Start Hailo GenAI server (see Hailo docs), then:
python -m rag_pi.server
# Auto-detects Hailo at localhost:8080
```

### Using Ollama

```bash
# Install ollama on Pi
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b

# Start RAG Pi (auto-detects ollama)
python -m rag_pi.server
```

### Using an explicit server URL

```bash
python -m rag_pi.server --server-url http://localhost:8080 --server-model llama-3.2-3b
```

### CPU-only (no accelerator needed)

```bash
python -m rag_pi.server --model qwen3-1.7b
# Downloads and runs Qwen3-1.7B directly on CPU
```

## API Endpoints

Identical to the Mac version:

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/chat` | Send message, get answer |
| POST | `/api/upload` | Upload and index a file |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents` | Clear all data |
| POST | `/api/clear_history` | Clear conversation history |
| GET | `/api/stats` | System info + backend type |
| GET | `/api/health` | Health check + backend |
| GET | `/docs` | Swagger UI |

### From iPhone / Android / any device

Any HTTP client on the same WiFi can use the API:

```python
# Python
import requests
r = requests.post("http://192.168.1.100:7860/api/chat",
                   json={"message": "When is Rohit working?"})
print(r.json()["answer"])
```

```dart
// Flutter
final response = await http.post(
  Uri.parse('http://192.168.1.100:7860/api/chat'),
  headers: {'Content-Type': 'application/json'},
  body: jsonEncode({'message': 'When is Rohit working?'}),
);
```

```javascript
// JavaScript / React Native
const res = await fetch('http://192.168.1.100:7860/api/chat', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({message: 'When is Rohit working?'}),
});
const data = await res.json();
```

## Auto-Start with systemd

```bash
# Edit the service file if your username/paths differ
nano rag_pi.service

# Install and enable
sudo cp rag_pi.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable rag_pi
sudo systemctl start rag_pi

# Check status
sudo systemctl status rag_pi

# View logs
journalctl -u rag_pi -f
```

## CLI Options

```bash
python -m rag_pi.server --help

--model {qwen3-1.7b,qwen2.5-3b,qwen3-1.7b-q4}
                        GGUF model for CPU fallback
--data-dir PATH         Storage directory (default: ./rag_data)
--port PORT             Server port (default: 7860)
--server-url URL        OpenAI-compatible server URL
--server-model NAME     Model name for external server
--share                 Public Gradio URL
--ingest FILE/DIR       Pre-index files before starting
```

## Architecture

```
  iPhone / Android / Browser / Any HTTP Client
      |
      |  WiFi (same network)
      |
      v
  +-----------------------------------------+
  |  Raspberry Pi 5 (Ubuntu 24.04)          |
  |                                         |
  |  rag_pi server (port 7860)              |
  |  +-----------------------------------+  |
  |  | FastAPI REST API + Gradio UI      |  |
  |  |                                   |  |
  |  |  Heuristic Router (no LLM call)   |  |
  |  |      |              |             |  |
  |  |  Structured     Semantic          |  |
  |  |  (pandas)       (LanceDB)         |  |
  |  |      |              |             |  |
  |  |      +------+-------+            |  |
  |  |             |                     |  |
  |  |         LLM Answer               |  |
  |  +-----------------------------------+  |
  |                                         |
  |  LLM Backend (auto-detected):           |
  |    [Hailo HAT+2] or [ollama] or [CPU]   |
  |                                         |
  |  Embeddings: Arctic Embed M v1.5 (CPU)  |
  +-----------------------------------------+
```

## Project Structure

```
rag_app_pi/
├── rag_pi/
│   ├── __init__.py       # Package exports
│   ├── __main__.py       # python -m rag_pi
│   ├── core.py           # RAGChat engine (parsing, chunking, routing, search)
│   ├── llm_backend.py    # LLM backend abstraction (Hailo/ollama/llama.cpp)
│   ├── api.py            # FastAPI REST endpoints
│   ├── ui.py             # Gradio web chat UI
│   └── server.py         # Entry point, combines API + UI
├── requirements.txt      # Pi-specific Python deps
├── pyproject.toml        # pip install support
├── setup.sh              # Ubuntu 24.04 automated setup
├── setup_hailo.sh        # Hailo AI HAT+ 2 setup (optional)
├── rag_pi.service        # systemd service for auto-start
└── README.md
```

## Stack

| Component | Choice | RAM |
|-----------|--------|-----|
| LLM (CPU) | Qwen3-1.7B Q8 | ~1.8 GB |
| LLM (Hailo) | Llama-3.2-3B (HEF) | offloaded to HAT+ 2 |
| Embeddings | Arctic Embed M v1.5 | ~450 MB |
| Vector DB | LanceDB | directory-based |
| API | FastAPI + uvicorn | minimal |
| UI | Gradio | web chat |

Total RAM (CPU mode): ~3 GB of 8 GB available.

## Supported File Types

- PDF (.pdf) - pymupdf4llm + LaTeX fallback
- DOCX (.docx) - headings, tables, headers/footers, footnotes
- CSV (.csv) - auto-detects headers, splits side-by-side tables
- XLSX (.xlsx) - same as CSV
- TXT, MD, JSON, LOG - plain text

## Comparison: Mac vs Pi Version

| Feature | Mac Version (`rag_app_updated`) | Pi Version (`rag_app_pi`) |
|---------|------|------|
| GPU | Apple Metal (MPS) | Hailo HAT+ 2 or CPU |
| Default model | Qwen3-4B | Qwen3-1.7B |
| Context window | 4096-8192 | 2048 |
| LLM backend | llama-cpp-python only | Hailo / ollama / llama.cpp |
| Embedding batch | 64 | 32 |
| `n_gpu_layers` | -1 (all on GPU) | 0 (CPU) |
| Extra dep | - | httpx (for server backends) |
| Auto-start | manual | systemd service |

## Hailo Resources

- Developer Zone: https://hailo.ai/developer-zone/
- RPi5 Examples: https://github.com/hailo-ai/hailo-rpi5-examples
- Community Forum: https://community.hailo.ai/
- HailoRT Docs: https://hailo.ai/developer-zone/documentation/
