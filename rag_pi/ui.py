"""
Gradio chat UI for RAG Pi — web interface accessible from any device.
"""

import gradio as gr
from pathlib import Path
from rag_pi.core import RAGChat
from rag_pi.llm_backend import MODELS


def create_ui(bot: RAGChat) -> gr.Blocks:
    info = MODELS.get(bot.model_key, {})

    def handle_upload(files):
        if not files: return "No files."
        results = []
        for f in files:
            fp = f if isinstance(f, str) else f.name
            r = bot.add_file(fp, Path(fp).name)
            results.append(f"[{r['status']}] {r['file']}: {r['chunks']} chunks"
                           + (f" | table {r['table_shape']}" if r.get('table_shape') else ""))
        s = bot.stats()
        results.append(f"\nTotal: {s['chunks']} chunks | {s['tables']} tables | Backend: {s['backend']}")
        return "\n".join(results)

    def handle_chat(msg, history):
        if not msg.strip():
            return "", history
        r = bot.chat(msg)
        answer = r["answer"]
        if r["sources"]:
            answer += f"\n\n*Sources: {', '.join(r['sources'])}* | Route: {r['route']}"
        history.append(gr.ChatMessage(role="user", content=msg))
        history.append(gr.ChatMessage(role="assistant", content=answer))
        return "", history

    def handle_list():
        docs = bot.list_documents()
        if not docs: return "No documents."
        lines = []
        for d in docs:
            extra = f" [table: {d['table_shape'][0]}r x {d['table_shape'][1]}c]" if d.get("table_shape") else ""
            lines.append(f"  {d['name']} -- {d['chunks']} chunks{extra}")
        return "\n".join(lines)

    def handle_clear():
        bot.clear()
        return "Cleared."

    with gr.Blocks(title="RAG Pi") as ui:
        gr.Markdown(
            "# RAG Pi - Raspberry Pi 5 Document Q&A\n"
            "Upload files, ask questions, get cited answers. "
            "CSV/XLSX for exact queries. PDF/DOCX for semantic search."
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### Documents")
                fu = gr.File(label="Upload", file_count="multiple",
                             file_types=[".pdf",".docx",".csv",".xlsx",".xls",".txt",".md",".json"],
                             type="filepath")
                ub = gr.Button("Index", variant="primary")
                us = gr.Textbox(label="Status", lines=5, interactive=False)
                ub.click(fn=handle_upload, inputs=[fu], outputs=[us])
                with gr.Row():
                    lb = gr.Button("List")
                    cb = gr.Button("Clear", variant="stop")
                di = gr.Textbox(label="Info", lines=4, interactive=False)
                lb.click(fn=handle_list, outputs=[di])
                cb.click(fn=handle_clear, outputs=[di])
                gr.Markdown(
                    f"### Stack\n"
                    f"- **LLM:** {info.get('desc', bot.model_key)}\n"
                    f"- **Backend:** {bot.backend_name}\n"
                    f"- **Embed:** Arctic Embed M v1.5\n"
                    f"- **DB:** LanceDB\n"
                    f"\n**API:** `POST /api/chat`\n"
                    f"**Docs:** `/docs` (Swagger)"
                )
            with gr.Column(scale=2, min_width=400):
                ch = gr.Chatbot(height=520)
                with gr.Row():
                    mi = gr.Textbox(placeholder="Ask about your documents...",
                                    scale=4, show_label=False, container=False)
                    sb = gr.Button("Send", variant="primary", scale=1)
                cc = gr.Button("Clear Chat")
                mi.submit(fn=handle_chat, inputs=[mi, ch], outputs=[mi, ch])
                sb.click(fn=handle_chat, inputs=[mi, ch], outputs=[mi, ch])
                cc.click(fn=lambda: ([], ""), outputs=[ch, mi])
    return ui
