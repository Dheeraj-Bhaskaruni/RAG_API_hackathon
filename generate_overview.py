#!/usr/bin/env python3
"""Simple executive overview plots for RAG Chat."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path(__file__).parent / "plots"
OUT_DIR.mkdir(exist_ok=True)

C = {
    "blue": "#3B82F6", "green": "#10B981", "orange": "#F59E0B",
    "red": "#EF4444", "purple": "#8B5CF6", "dark": "#1F2937",
    "gray": "#6B7280", "teal": "#14B8A6", "indigo": "#6366F1",
}


def box(ax, x, y, w, h, text, color, sub=None, fs=12):
    ax.add_patch(mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.2",
        facecolor=color, edgecolor="white", linewidth=2, alpha=0.9))
    ax.text(x + w/2, y + h/2 + (0.15 if sub else 0), text,
            ha="center", va="center", fontsize=fs, fontweight="bold", color="white")
    if sub:
        ax.text(x + w/2, y + h/2 - 0.22, sub,
                ha="center", va="center", fontsize=8, color="white", alpha=0.85)


def arrow(ax, x1, y1, x2, y2, label=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=C["dark"], lw=2))
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2 + 0.12, label,
                ha="center", fontsize=8, color=C["gray"], style="italic")


# ═══════════════════════════════════════════════════════════════
# PLOT 1: Mac RAG Overview
# ═══════════════════════════════════════════════════════════════

def plot_mac_overview():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(7, 6.6, "RAG Chat — Mac Version", ha="center",
            fontsize=20, fontweight="bold", color=C["dark"])

    # Row 1: Input
    box(ax, 0.5, 5.0, 2.5, 0.9, "Upload Files", C["blue"],
        sub="PDF, DOCX, CSV, XLSX")

    # Row 2: Processing
    arrow(ax, 1.75, 5.0, 1.75, 4.5)
    box(ax, 0.5, 3.5, 2.5, 0.9, "Parse + Chunk", C["purple"],
        sub="Text + row-aware")

    # Row 3: Store
    arrow(ax, 1.75, 3.5, 1.75, 3.0)
    box(ax, 0.5, 2.0, 2.5, 0.9, "Embed + Store", C["green"],
        sub="Arctic Embed + LanceDB")

    # Row 4: Query
    arrow(ax, 1.75, 2.0, 1.75, 1.5)
    box(ax, 0.5, 0.5, 2.5, 0.9, "Search + Answer", C["orange"],
        sub="Heuristic route + LLM")

    # Center: The server
    box(ax, 4.5, 2.8, 4.5, 2.2, "FastAPI Server", C["teal"], fs=16,
        sub=":7860  |  Qwen3-4B  |  Metal GPU")

    arrow(ax, 3.0, 1.0, 4.5, 3.0)

    # Right: Clients
    clients = [
        (10.5, 5.0, "Browser", "Gradio UI"),
        (10.5, 3.6, "iPhone / Android", "REST API"),
        (10.5, 2.2, "Flutter / React", "HTTP POST"),
        (10.5, 0.8, "Python / curl", "requests.post()"),
    ]
    for cx, cy, name, sub in clients:
        box(ax, cx, cy, 3.0, 0.9, name, C["purple"], sub=sub)
        arrow(ax, 9.0, 3.9, cx, cy + 0.45)

    # WiFi label
    ax.text(9.7, 4.7, "WiFi", fontsize=10, fontweight="bold", color=C["red"],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEE2E2",
                     edgecolor=C["red"], alpha=0.8))

    fig.savefig(OUT_DIR / "4_mac_overview.png", dpi=200, bbox_inches="tight")
    print("  Saved: 4_mac_overview.png")
    plt.close()


# ═══════════════════════════════════════════════════════════════
# PLOT 2: Raspberry Pi Overview
# ═══════════════════════════════════════════════════════════════

def plot_pi_overview():
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(7, 6.6, "RAG Chat — Raspberry Pi 5 + Hailo AI HAT+ 2", ha="center",
            fontsize=20, fontweight="bold", color=C["dark"])

    # Row 1: Input
    box(ax, 0.5, 5.0, 2.5, 0.9, "Upload Files", C["blue"],
        sub="PDF, DOCX, CSV, XLSX")

    # Row 2: Processing
    arrow(ax, 1.75, 5.0, 1.75, 4.5)
    box(ax, 0.5, 3.5, 2.5, 0.9, "Parse + Chunk", C["purple"],
        sub="Same as Mac version")

    # Row 3: Store
    arrow(ax, 1.75, 3.5, 1.75, 3.0)
    box(ax, 0.5, 2.0, 2.5, 0.9, "Embed + Store", C["green"],
        sub="Arctic Embed (CPU)")

    # Row 4: Query
    arrow(ax, 1.75, 2.0, 1.75, 1.5)
    box(ax, 0.5, 0.5, 2.5, 0.9, "Search + Answer", C["orange"],
        sub="Same routing logic")

    # Center: Pi server
    box(ax, 4.5, 3.5, 4.5, 1.5, "Pi 5 Server", C["teal"], fs=16,
        sub=":7860  |  Same API endpoints")

    arrow(ax, 3.0, 1.0, 4.5, 4.0)

    # Below server: LLM backends
    box(ax, 4.0, 1.5, 2.3, 0.9, "Hailo-10H", C["red"],
        sub="hailo-ollama :8000")
    box(ax, 6.7, 1.5, 2.3, 0.9, "CPU Fallback", C["orange"],
        sub="llama.cpp / ollama")

    arrow(ax, 6.75, 3.5, 5.15, 2.4, "auto-detect")
    arrow(ax, 6.75, 3.5, 7.85, 2.4)

    # Bottom center
    ax.text(6.5, 0.6, "40 TOPS NPU", fontsize=9, fontweight="bold", color=C["red"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#FEE2E2",
                     edgecolor=C["red"], alpha=0.8))
    ax.text(6.5, 0.15, "Qwen2.5-1.5B @ ~6.7 tok/s", fontsize=9, color=C["gray"])

    # Right: Clients
    clients = [
        (10.5, 5.0, "Browser", "Gradio UI"),
        (10.5, 3.6, "iPhone / Android", "REST API"),
        (10.5, 2.2, "Flutter / React", "HTTP POST"),
        (10.5, 0.8, "Python / curl", "requests.post()"),
    ]
    for cx, cy, name, sub in clients:
        box(ax, cx, cy, 3.0, 0.9, name, C["purple"], sub=sub)
        arrow(ax, 9.0, 4.25, cx, cy + 0.45)

    # WiFi label
    ax.text(9.7, 5.0, "WiFi", fontsize=10, fontweight="bold", color=C["red"],
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEE2E2",
                     edgecolor=C["red"], alpha=0.8))

    # systemd badge
    ax.text(5.0, 5.4, "systemd auto-start", fontsize=9, fontweight="bold",
            color=C["green"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#D1FAE5",
                     edgecolor=C["green"], alpha=0.8))
    ax.text(7.5, 5.4, "Ubuntu 24.04", fontsize=9, fontweight="bold",
            color=C["indigo"],
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#E0E7FF",
                     edgecolor=C["indigo"], alpha=0.8))

    fig.savefig(OUT_DIR / "5_pi_overview.png", dpi=200, bbox_inches="tight")
    print("  Saved: 5_pi_overview.png")
    plt.close()


if __name__ == "__main__":
    print("Generating overview plots...")
    plot_mac_overview()
    plot_pi_overview()
    print("Done!")
