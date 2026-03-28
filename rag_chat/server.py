"""
Server entry point — runs FastAPI REST API + Gradio UI on a single port.

    python -m rag_chat.server
    python -m rag_chat.server --model qwen3-4b --port 8080

API available at:  http://localhost:7860/api/...
Swagger docs at:   http://localhost:7860/docs
Chat UI at:        http://localhost:7860/
"""

import argparse
import logging
import gradio as gr

from rag_chat.core import RAGChat, MODELS
from rag_chat.api import create_api
from rag_chat.ui import create_ui

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rag_chat")


def main():
    parser = argparse.ArgumentParser(description="RAG Chat Server")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen3-1.7b")
    parser.add_argument("--data-dir", default="./rag_data")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Public Gradio URL")
    parser.add_argument("--ingest", nargs="+", help="Pre-ingest files/dirs")
    args = parser.parse_args()

    # Create core engine
    bot = RAGChat(model=args.model, data_dir=args.data_dir)

    # Pre-ingest
    if args.ingest:
        from pathlib import Path
        from rag_chat.core import PARSERS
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
    log.info("Models loaded.")

    # Create FastAPI + Gradio
    api = create_api(bot)
    ui = create_ui(bot)

    # Mount Gradio onto FastAPI
    app = gr.mount_gradio_app(api, ui, path="/")

    log.info(f"Starting server on port {args.port}")
    log.info(f"  Chat UI:  http://localhost:{args.port}/")
    log.info(f"  REST API: http://localhost:{args.port}/api/chat")
    log.info(f"  Swagger:  http://localhost:{args.port}/docs")

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
