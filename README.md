# RAG Chat - Local Document Q&A

Local RAG (Retrieval Augmented Generation) app with hybrid structured + semantic search routing. Upload PDF, DOCX, CSV, XLSX files and ask questions with cited answers. Fully offline after first model download.

**Two versions in this repo:**

| Version | Platform | LLM Backend | Directory |
|---------|----------|-------------|-----------|
| **Mac** | macOS (Apple Silicon) | llama-cpp-python + Metal GPU | `rag_chat/` |
| **Pi** | Raspberry Pi 5 (Ubuntu 24.04) | Hailo HAT+ 2 / ollama / CPU | `rag_pi/` |

Both versions share the **same REST API** (`/api/chat`, `/api/upload`, etc.), so any client app works with either.

---

## Mac Version (rag_chat/)

Uses Apple Metal GPU for fast inference. Qwen3-4B model, ~2.4s per query.

### Quick Start

```bash
pip install -r requirements.txt
python -m rag_chat.server --model qwen3-4b
# Open http://localhost:7860
```

### SDK Usage

```python
from rag_chat import RAGChat

bot = RAGChat(model="qwen3-4b")
bot.load_models()
bot.add_file("schedule.csv")
r = bot.chat("When is Rohit working Thursday?")
print(r["answer"])
```

### Docker

```bash
docker build -t rag-chat .
docker run -p 7860:7860 -v rag_data:/app/rag_data rag-chat
```

---

## Pi Version (rag_pi/)

For Raspberry Pi 5 with optional Hailo AI HAT+ 2 (26 TOPS). Acts as a server for any device on the same WiFi.

See [README_PI.md](README_PI.md) for full Pi documentation.

### Quick Start on Pi

```bash
# Clone this repo on your Pi
git clone https://github.com/Dheeraj-Bhaskaruni/test.git
cd test

# Run setup (installs system deps, creates venv)
chmod +x setup.sh
./setup.sh

# Start server
source venv/bin/activate
python -m rag_pi.server
```

### Optional: Hailo AI HAT+ 2

```bash
chmod +x setup_hailo.sh
./setup_hailo.sh
```

### Auto-start on boot

```bash
sudo cp rag_pi.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable rag_pi
sudo systemctl start rag_pi
```

---

## API Endpoints (both versions)

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/chat` | Send message, get answer |
| POST | `/api/upload` | Upload and index a file |
| GET | `/api/documents` | List indexed documents |
| DELETE | `/api/documents` | Clear all data |
| POST | `/api/clear_history` | Clear conversation history |
| GET | `/api/stats` | System info |
| GET | `/api/health` | Health check |
| GET | `/docs` | Swagger UI |

### Example: Call from any device

```bash
# Upload
curl -X POST http://<server-ip>:7860/api/upload -F "file=@schedule.csv"

# Chat
curl -X POST http://<server-ip>:7860/api/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "When is Rohit working Thursday?"}'
```

### Flutter / React Native / Python Client

```python
import requests
r = requests.post("http://192.168.1.100:7860/api/chat",
                   json={"message": "When is Rohit working?"})
print(r.json()["answer"])
```

---

## Architecture

```
  Any Device (iPhone / Android / Browser / CLI)
      |
      |  POST /api/chat  {"message": "..."}
      |
      v
  +------------------------------------------+
  |  RAG Server (Mac or Pi)                  |
  |                                          |
  |  Heuristic Router (instant, no LLM)      |
  |      |                |                  |
  |  Structured        Semantic              |
  |  (pandas exact)    (LanceDB vectors)     |
  |      |                |                  |
  |      +-------+--------+                 |
  |              |                           |
  |          LLM Answer + Citations          |
  |                                          |
  |  Mac: Metal GPU  |  Pi: Hailo/CPU       |
  +------------------------------------------+
```

## Project Structure

```
.
├── rag_chat/              # Mac version
│   ├── __init__.py
│   ├── __main__.py
│   ├── core.py            # RAG engine (Metal GPU)
│   ├── api.py             # FastAPI REST
│   ├── ui.py              # Gradio web UI
│   └── server.py          # Entry point
│
├── rag_pi/                # Pi version
│   ├── __init__.py
│   ├── __main__.py
│   ├── core.py            # RAG engine (CPU/Hailo)
│   ├── llm_backend.py     # Backend abstraction (Hailo/ollama/CPU)
│   ├── api.py             # FastAPI REST (same endpoints)
│   ├── ui.py              # Gradio web UI
│   └── server.py          # Entry point
│
├── requirements.txt       # Mac dependencies
├── requirements_pi.txt    # Pi dependencies
├── pyproject.toml         # Mac package config
├── pyproject_pi.toml      # Pi package config
├── Dockerfile             # Mac Docker
├── setup.sh               # Pi Ubuntu 24.04 setup
├── setup_hailo.sh         # Pi Hailo HAT+ 2 setup
├── rag_pi.service         # Pi systemd auto-start
├── README.md              # This file
└── README_PI.md           # Detailed Pi documentation
```

## Stack

| Component | Mac | Pi |
|-----------|-----|-----|
| LLM | Qwen3-4B (Metal GPU) | Qwen3-1.7B (CPU) or Hailo |
| Embeddings | Arctic Embed M v1.5 (MPS) | Arctic Embed M v1.5 (CPU) |
| Vector DB | LanceDB | LanceDB |
| API | FastAPI | FastAPI |
| UI | Gradio | Gradio |
| Total RAM | ~3.5 GB | ~3 GB |
