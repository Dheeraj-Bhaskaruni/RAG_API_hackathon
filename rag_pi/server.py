"""
Server entry point — runs FastAPI REST API + Gradio UI on a single port.

    python -m rag_pi.server
    python -m rag_pi.server --model qwen3-1.7b --port 7860
    python -m rag_pi.server --server-url http://localhost:8080  # use Hailo/ollama

API available at:  http://<pi-ip>:7860/api/...
Swagger docs at:   http://<pi-ip>:7860/docs
Chat UI at:        http://<pi-ip>:7860/
"""

import argparse
import logging
import socket
import gradio as gr

from rag_pi.core import RAGChat
from rag_pi.llm_backend import MODELS
from rag_pi.api import create_api
from rag_pi.ui import create_ui

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rag_pi")


def _get_local_ip() -> str:
    """Get the Pi's local IP address for display."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def main():
    parser = argparse.ArgumentParser(description="RAG Pi Server")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen3-1.7b",
                        help="GGUF model for CPU fallback (default: qwen3-1.7b)")
    parser.add_argument("--data-dir", default="./rag_data",
                        help="Storage directory (default: ./rag_data)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--server-url", default=None,
                        help="OpenAI-compatible server URL (e.g. http://localhost:8080 for Hailo)")
    parser.add_argument("--server-model", default=None,
                        help="Model name to use with external server")
    parser.add_argument("--share", action="store_true", help="Public Gradio URL")
    parser.add_argument("--ingest", nargs="+", help="Pre-ingest files/dirs")
    args = parser.parse_args()

    # Create core engine
    bot = RAGChat(
        model=args.model,
        data_dir=args.data_dir,
        server_url=args.server_url,
        server_model=args.server_model,
    )

    # Pre-ingest
    if args.ingest:
        from pathlib import Path
        from rag_pi.core import PARSERS
        for p in args.ingest:
            pt = Path(p)
            if pt.is_file():
                r = bot.add_file(str(pt))
                print(f"[{r['status']}] {r['file']}: {r['chunks']} chunks")
            elif pt.is_dir():
                for f in sorted(pt.rglob("*")):
                    if f.suffix.lower() in PARSERS and f.is_file():
                        r = bot.add_file(str(f))
                        print(f"[{r['status']}] {r['file']}: {r['chunks']} chunks")

    # Load models
    log.info("Loading models (first run downloads ~1.5 GB)...")
    bot.load_models()
    log.info(f"Models loaded. Backend: {bot.backend_name}")

    # Create FastAPI + Gradio
    api = create_api(bot)
    ui = create_ui(bot)
    app = gr.mount_gradio_app(api, ui, path="/")

    local_ip = _get_local_ip()
    log.info(f"Starting server on port {args.port}")
    log.info(f"  Chat UI:  http://{local_ip}:{args.port}/")
    log.info(f"  REST API: http://{local_ip}:{args.port}/api/chat")
    log.info(f"  Swagger:  http://{local_ip}:{args.port}/docs")
    log.info(f"  Backend:  {bot.backend_name}")

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
