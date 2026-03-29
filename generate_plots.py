#!/usr/bin/env python3
"""
RAG Chat — System Pipeline Plots
Generates end-to-end architecture diagrams for Mac and Pi versions.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

# Color palette (same as HackaTag)
COLORS = {
    "blue": "#3B82F6",
    "green": "#10B981",
    "orange": "#F59E0B",
    "red": "#EF4444",
    "purple": "#8B5CF6",
    "pink": "#EC4899",
    "gray": "#6B7280",
    "dark": "#1F2937",
    "light": "#F3F4F6",
    "teal": "#14B8A6",
    "indigo": "#6366F1",
}


# ═══════════════════════════════════════════════════════════════════
# PLOT 1: End-to-End System Pipeline (both Mac + Pi)
# ═══════════════════════════════════════════════════════════════════

def plot_pipeline():
    fig, ax = plt.subplots(figsize=(18, 11))
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 11)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(x, y, w, h, text, color, fontsize=10, subtext=None):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                        facecolor=color, edgecolor=COLORS["dark"], linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.12 if subtext else 0), text,
                ha="center", va="center", fontsize=fontsize, fontweight="bold", color="white")
        if subtext:
            ax.text(x + w/2, y + h/2 - 0.18, subtext,
                    ha="center", va="center", fontsize=7, color="white", alpha=0.9)

    def arrow(x1, y1, x2, y2, text=None, color=None):
        c = color or COLORS["gray"]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=1.5))
        if text:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx, my + 0.15, text, ha="center", va="bottom", fontsize=7,
                    color=c, style="italic")

    # Title
    ax.text(9, 10.5, "RAG Chat — End-to-End System Pipeline", ha="center",
            fontsize=20, fontweight="bold", color=COLORS["dark"])

    # ========== DOCUMENT LAYER ==========
    ax.text(0.5, 9.8, "DOCUMENT LAYER", fontsize=9, fontweight="bold", color=COLORS["gray"])
    draw_box(0.3, 8.8, 1.8, 0.8, "PDF", COLORS["blue"], subtext="pymupdf4llm")
    draw_box(2.4, 8.8, 1.8, 0.8, "DOCX", COLORS["blue"], subtext="python-docx")
    draw_box(4.5, 8.8, 1.8, 0.8, "CSV / XLSX", COLORS["blue"], subtext="pandas + openpyxl")
    draw_box(6.6, 8.8, 1.8, 0.8, "TXT / MD", COLORS["blue"], subtext="plain text")

    # ========== PROCESSING LAYER ==========
    ax.text(0.5, 8.0, "PROCESSING LAYER", fontsize=9, fontweight="bold", color=COLORS["gray"])
    draw_box(0.3, 7.0, 2.5, 0.8, "Text Extraction", COLORS["purple"],
             subtext="LaTeX fallback, headers")
    draw_box(3.2, 7.0, 2.5, 0.8, "Normalize + Split", COLORS["purple"],
             subtext="Side-by-side tables")
    draw_box(6.1, 7.0, 2.5, 0.8, "Chunk (rows/text)", COLORS["purple"],
             subtext="5 rows or 512 chars")

    arrow(1.2, 8.8, 1.5, 7.8)
    arrow(3.3, 8.8, 3.5, 7.8)
    arrow(5.4, 8.8, 5.4, 7.8)
    arrow(7.5, 8.8, 7.3, 7.8)
    arrow(2.8, 7.4, 3.2, 7.4)
    arrow(5.7, 7.4, 6.1, 7.4)

    # ========== STORAGE LAYER ==========
    ax.text(0.5, 6.2, "STORAGE LAYER", fontsize=9, fontweight="bold", color=COLORS["gray"])
    draw_box(0.3, 5.2, 2.5, 0.8, "Embeddings", COLORS["green"],
             subtext="Arctic Embed M v1.5")
    draw_box(3.2, 5.2, 2.5, 0.8, "LanceDB", COLORS["green"],
             subtext="Vector store (768d)")
    draw_box(6.1, 5.2, 2.5, 0.8, "DataFrames", COLORS["green"],
             subtext="pandas (structured)")

    arrow(7.3, 7.0, 7.3, 6.0, "structured")
    arrow(4.5, 7.0, 1.5, 6.0, "embed")
    arrow(2.8, 5.6, 3.2, 5.6, "vectors")

    # ========== QUERY LAYER ==========
    ax.text(0.5, 4.4, "QUERY LAYER", fontsize=9, fontweight="bold", color=COLORS["gray"])
    draw_box(0.3, 3.4, 2.5, 0.8, "Heuristic Router", COLORS["orange"],
             subtext="Instant, no LLM call")
    draw_box(3.2, 3.4, 2.5, 0.8, "Semantic Search", COLORS["indigo"],
             subtext="Vector + keyword")
    draw_box(6.1, 3.4, 2.5, 0.8, "Structured Query", COLORS["indigo"],
             subtext="DataFrame lookup")

    arrow(1.5, 5.2, 1.5, 4.2, "query")
    arrow(2.8, 3.8, 3.2, 3.8, "rag")
    arrow(2.8, 3.6, 6.1, 3.6, "structured")
    arrow(4.5, 5.2, 4.5, 4.2)
    arrow(7.3, 5.2, 7.3, 4.2)

    # ========== LLM LAYER (the key difference) ==========
    ax.text(0.5, 2.6, "LLM LAYER", fontsize=9, fontweight="bold", color=COLORS["gray"])

    # Mac box
    draw_box(0.3, 1.6, 4.0, 0.8, "Mac: llama-cpp + Metal GPU", COLORS["orange"],
             subtext="Qwen3-4B, n_gpu_layers=-1")

    # Pi box
    draw_box(4.7, 1.6, 4.0, 0.8, "Pi: Hailo-10H / ollama / CPU", COLORS["red"],
             subtext="hailo-ollama :8000, Qwen2.5-1.5B")

    arrow(4.5, 3.4, 2.3, 2.4, "context")
    arrow(4.5, 3.4, 6.7, 2.4, "context")

    # Answer output
    draw_box(2.5, 0.5, 4.0, 0.7, "Answer + Citations", COLORS["teal"],
             subtext="Sources, route, table_used")
    arrow(2.3, 1.6, 4.5, 1.2)
    arrow(6.7, 1.6, 4.5, 1.2)

    # ========== API LAYER (right side — "pushing out APIs everywhere") ==========
    ax.text(10.0, 9.8, "API LAYER — SERVING EVERYWHERE", fontsize=9, fontweight="bold",
            color=COLORS["red"])

    draw_box(9.5, 8.8, 3.0, 0.8, "FastAPI Server", COLORS["green"],
             subtext="0.0.0.0:7860, CORS *")
    draw_box(13.0, 8.8, 3.0, 0.8, "Gradio Web UI", COLORS["green"],
             subtext="Mounted at /")

    # API endpoints
    draw_box(9.5, 7.6, 2.2, 0.55, "POST /api/chat", COLORS["blue"], fontsize=9)
    draw_box(12.0, 7.6, 2.2, 0.55, "POST /api/upload", COLORS["blue"], fontsize=9)
    draw_box(14.5, 7.6, 2.2, 0.55, "GET /api/stats", COLORS["blue"], fontsize=9)
    draw_box(9.5, 6.9, 2.2, 0.55, "GET /api/health", COLORS["blue"], fontsize=9)
    draw_box(12.0, 6.9, 2.2, 0.55, "GET /api/documents", COLORS["blue"], fontsize=9)
    draw_box(14.5, 6.9, 2.2, 0.55, "GET /docs", COLORS["blue"], fontsize=9,
             subtext="Swagger")

    arrow(11.0, 8.8, 11.0, 8.15)
    arrow(13.5, 8.8, 13.5, 8.15)
    arrow(15.5, 8.8, 15.5, 8.15)

    # Connect to clients
    ax.text(10.0, 6.0, "CLIENTS — ANY DEVICE ON WIFI", fontsize=9, fontweight="bold",
            color=COLORS["red"])

    draw_box(9.5, 5.0, 2.0, 0.8, "iPhone", COLORS["purple"], subtext="Swift / REST")
    draw_box(11.8, 5.0, 2.0, 0.8, "Android", COLORS["purple"], subtext="Kotlin / REST")
    draw_box(14.1, 5.0, 2.5, 0.8, "Web Browser", COLORS["purple"], subtext="Gradio UI / fetch")

    arrow(10.5, 6.9, 10.5, 5.8, "WiFi")
    arrow(12.8, 6.9, 12.8, 5.8, "WiFi")
    arrow(15.3, 6.9, 15.3, 5.8, "WiFi")

    draw_box(9.5, 3.8, 2.0, 0.8, "Flutter App", COLORS["purple"], subtext="Cross-platform")
    draw_box(11.8, 3.8, 2.0, 0.8, "Python Script", COLORS["purple"], subtext="requests lib")
    draw_box(14.1, 3.8, 2.5, 0.8, "curl / CLI", COLORS["purple"], subtext="Terminal")

    arrow(10.5, 5.0, 10.5, 4.6)
    arrow(12.8, 5.0, 12.8, 4.6)
    arrow(15.3, 5.0, 15.3, 4.6)

    # Connect engine to API
    arrow(8.6, 5.6, 9.5, 5.6, "JSON")
    arrow(8.6, 7.4, 9.5, 7.6, "REST")

    # ========== DEPLOYMENT BOXES ==========
    ax.text(10.0, 3.0, "DEPLOYMENT", fontsize=9, fontweight="bold", color=COLORS["gray"])

    draw_box(9.5, 2.0, 3.5, 0.8, "Mac: Metal GPU", COLORS["orange"],
             subtext="~2.4s/query, Qwen3-4B")
    draw_box(13.5, 2.0, 3.5, 0.8, "Pi 5: Hailo-10H", COLORS["red"],
             subtext="~6.7 tok/s, systemd auto-start")

    arrow(11.25, 3.8, 11.25, 2.8)
    arrow(15.25, 3.8, 15.25, 2.8)

    # ========== Legend ==========
    ax.text(0.3, 0.0, "Pipeline Flow:", fontsize=10, fontweight="bold", color=COLORS["dark"])
    ax.text(0.3, -0.45, "Documents (PDF/CSV/DOCX) \u2192 Parse + Chunk \u2192 Embed (Arctic) \u2192 LanceDB + DataFrames \u2192 Route (heuristic) \u2192 Search \u2192 LLM Answer \u2192 REST API \u2192 Any Device",
            fontsize=9, color=COLORS["gray"])
    ax.text(0.3, -0.85, "API serves all devices on same WiFi: iPhone, Android, browser, Flutter, Python, curl \u2014 identical endpoints on both Mac and Pi",
            fontsize=9, color=COLORS["red"], style="italic")

    fig.savefig(OUT_DIR / "1_rag_pipeline.png", dpi=200, bbox_inches="tight")
    print("  Saved: 1_rag_pipeline.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# PLOT 2: Mac vs Pi — What Changed
# ═══════════════════════════════════════════════════════════════════

def plot_mac_vs_pi():
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(x, y, w, h, text, color, fontsize=10, subtext=None):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                        facecolor=color, edgecolor=COLORS["dark"], linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.12 if subtext else 0), text,
                ha="center", va="center", fontsize=fontsize, fontweight="bold", color="white")
        if subtext:
            ax.text(x + w/2, y + h/2 - 0.18, subtext,
                    ha="center", va="center", fontsize=7, color="white", alpha=0.9)

    def draw_box_outline(x, y, w, h, text, color, fontsize=10, subtext=None):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                        facecolor="white", edgecolor=color, linewidth=2, alpha=0.9)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.12 if subtext else 0), text,
                ha="center", va="center", fontsize=fontsize, fontweight="bold", color=color)
        if subtext:
            ax.text(x + w/2, y + h/2 - 0.18, subtext,
                    ha="center", va="center", fontsize=7, color=COLORS["gray"])

    # Title
    ax.text(8, 8.6, "Mac vs Pi — What Changed", ha="center",
            fontsize=18, fontweight="bold", color=COLORS["dark"])

    # Headers
    ax.text(2.5, 8.0, "SHARED (unchanged)", ha="center", fontsize=11,
            fontweight="bold", color=COLORS["green"])
    ax.text(8, 8.0, "MAC VERSION", ha="center", fontsize=11,
            fontweight="bold", color=COLORS["orange"])
    ax.text(13.5, 8.0, "PI VERSION", ha="center", fontsize=11,
            fontweight="bold", color=COLORS["red"])

    # Shared components
    shared = [
        ("Parsers", "PDF, DOCX, CSV, XLSX"),
        ("Chunking", "Row-aware + text"),
        ("Embeddings", "Arctic Embed M v1.5"),
        ("Vector Store", "LanceDB 768d"),
        ("Heuristic Router", "No LLM call"),
        ("Structured Query", "DataFrame lookup"),
        ("REST API", "FastAPI, same endpoints"),
        ("Web UI", "Gradio"),
    ]
    for i, (name, sub) in enumerate(shared):
        y = 7.2 - i * 0.75
        draw_box(0.3, y, 4.2, 0.6, name, COLORS["green"], fontsize=9, subtext=sub)

    # Mac column
    mac = [
        ("llama-cpp-python", "Direct in-process"),
        ("Metal GPU", "n_gpu_layers=-1"),
        ("Qwen3-4B Q4_K_M", "~3 GB RAM"),
        ("ctx=4096", "Larger context"),
        ("batch_size=64", "Faster embedding"),
        ("MPS", "Apple Silicon"),
        ("Dockerfile", "Docker support"),
        ("Manual start", "python -m rag_chat.server"),
    ]
    for i, (name, sub) in enumerate(mac):
        y = 7.2 - i * 0.75
        draw_box(5.5, y, 4.5, 0.6, name, COLORS["orange"], fontsize=9, subtext=sub)

    # Pi column — highlight changes
    pi = [
        ("llm_backend.py", "NEW: Backend abstraction", COLORS["red"]),
        ("hailo-ollama", "CHANGED: Hailo-10H :8000", COLORS["red"]),
        ("Qwen2.5-1.5B", "CHANGED: Smaller model", COLORS["red"]),
        ("ctx=2048", "CHANGED: Fits 8GB", COLORS["red"]),
        ("batch_size=32", "CHANGED: Less RAM", COLORS["red"]),
        ("CPU / Hailo NPU", "CHANGED: No MPS", COLORS["red"]),
        ("setup.sh", "NEW: Ubuntu 24.04 setup", COLORS["red"]),
        ("systemd service", "NEW: Auto-start on boot", COLORS["red"]),
    ]
    for i, (name, sub, color) in enumerate(pi):
        y = 7.2 - i * 0.75
        draw_box(10.5, y, 5.0, 0.6, name, color, fontsize=9, subtext=sub)

    # Summary at bottom
    ax.text(8, 0.8, "Same app, same API, same endpoints — just different LLM backend and resource tuning",
            ha="center", fontsize=11, fontweight="bold", color=COLORS["dark"])
    ax.text(8, 0.35, "Any client app works with BOTH versions without code changes",
            ha="center", fontsize=10, color=COLORS["green"], style="italic")

    fig.savefig(OUT_DIR / "2_mac_vs_pi.png", dpi=200, bbox_inches="tight")
    print("  Saved: 2_mac_vs_pi.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# PLOT 3: API Everywhere — Client Access Diagram
# ═══════════════════════════════════════════════════════════════════

def plot_api_everywhere():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(x, y, w, h, text, color, fontsize=10, subtext=None):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                        facecolor=color, edgecolor=COLORS["dark"], linewidth=1.5, alpha=0.85)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.12 if subtext else 0), text,
                ha="center", va="center", fontsize=fontsize, fontweight="bold", color="white")
        if subtext:
            ax.text(x + w/2, y + h/2 - 0.2, subtext,
                    ha="center", va="center", fontsize=7, color="white", alpha=0.9)

    def arrow(x1, y1, x2, y2, text=None, color=None):
        c = color or COLORS["gray"]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=c, lw=2))
        if text:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx, my + 0.15, text, ha="center", va="bottom", fontsize=8,
                    color=c, style="italic")

    ax.text(7, 7.5, "RAG Chat API — Pushing Out APIs Everywhere",
            ha="center", fontsize=18, fontweight="bold", color=COLORS["dark"])

    # Center: Server
    draw_box(4.5, 4.0, 5.0, 1.5, "RAG Server", COLORS["green"],
             fontsize=14, subtext="FastAPI + Gradio  |  :7860  |  CORS *")

    # API endpoints inside
    endpoints = ["/api/chat", "/api/upload", "/api/docs", "/api/stats",
                 "/api/health", "/api/clear"]
    for i, ep in enumerate(endpoints):
        col = i % 3
        row = i // 3
        x = 4.8 + col * 1.55
        y = 4.15 + (1 - row) * 0.45
        ax.text(x + 0.6, y + 0.15, ep, ha="center", fontsize=7,
                color="white", alpha=0.8,
                bbox=dict(boxstyle="round,pad=0.15", facecolor=COLORS["blue"],
                         edgecolor="none", alpha=0.6))

    # Clients radiating out
    clients = [
        (1.0, 6.5, 2.5, 0.7, "iPhone (Swift)", COLORS["purple"], "HTTP POST"),
        (10.5, 6.5, 2.5, 0.7, "Android (Kotlin)", COLORS["purple"], "HTTP POST"),
        (0.2, 4.2, 2.8, 0.7, "Flutter App", COLORS["indigo"], "http.post()"),
        (11.0, 4.2, 2.8, 0.7, "React / Next.js", COLORS["indigo"], "fetch()"),
        (0.5, 2.0, 2.5, 0.7, "Python Script", COLORS["blue"], "requests.post()"),
        (11.0, 2.0, 2.5, 0.7, "curl / CLI", COLORS["blue"], "curl -X POST"),
        (4.5, 6.5, 2.0, 0.7, "Web Browser", COLORS["teal"], "Gradio UI"),
        (7.5, 6.5, 2.5, 0.7, "Desktop App", COLORS["teal"], "Electron"),
    ]

    for cx, cy, cw, ch, name, color, sub in clients:
        draw_box(cx, cy, cw, ch, name, color, fontsize=9, subtext=sub)
        # Arrow to/from server
        if cx < 4.5:
            arrow(cx + cw, cy + ch/2, 4.5, 4.75, color=COLORS["green"])
        elif cx > 9.5:
            arrow(cx, cy + ch/2, 9.5, 4.75, color=COLORS["green"])
        else:
            if cy > 5.5:
                arrow(cx + cw/2, cy, cx + cw/2, 5.5, color=COLORS["green"])

    # Server backends
    draw_box(3.0, 1.5, 3.5, 0.7, "Mac: Metal GPU", COLORS["orange"],
             fontsize=9, subtext="Qwen3-4B, ~2.4s/query")
    draw_box(7.5, 1.5, 3.5, 0.7, "Pi: Hailo-10H", COLORS["red"],
             fontsize=9, subtext="hailo-ollama, ~6.7 tok/s")

    arrow(7.0, 4.0, 4.75, 2.2, "Mac")
    arrow(7.0, 4.0, 9.25, 2.2, "Pi")

    ax.text(7, 0.7, "Same WiFi network = any device can chat with your documents",
            ha="center", fontsize=11, fontweight="bold", color=COLORS["dark"])
    ax.text(7, 0.25, "Zero cloud dependency. Fully local. Session-only storage.",
            ha="center", fontsize=10, color=COLORS["green"], style="italic")

    fig.savefig(OUT_DIR / "3_api_everywhere.png", dpi=200, bbox_inches="tight")
    print("  Saved: 3_api_everywhere.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating RAG Chat system plots...")
    plot_pipeline()
    plot_mac_vs_pi()
    plot_api_everywhere()
    print("Done! All plots saved to plots/")
