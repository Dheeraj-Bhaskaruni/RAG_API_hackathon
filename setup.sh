#!/bin/bash
# =============================================================================
# RAG Pi — Ubuntu 24.04 Setup Script for Raspberry Pi 5
# =============================================================================
# Run: chmod +x setup.sh && ./setup.sh
# =============================================================================

set -e

echo "=========================================="
echo "  RAG Pi — Raspberry Pi 5 Setup"
echo "=========================================="

# --- System packages ---
echo "[1/6] Installing system packages..."
sudo apt update
sudo apt install -y \
    python3 python3-pip python3-venv python3-dev \
    build-essential cmake \
    libopenblas-dev liblapack-dev \
    git wget curl

# --- Python venv ---
echo "[2/6] Creating Python virtual environment..."
cd "$(dirname "$0")"
PROJECT_DIR=$(pwd)

if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate

# --- Upgrade pip ---
echo "[3/6] Upgrading pip..."
pip install --upgrade pip setuptools wheel

# --- Install llama-cpp-python for ARM64 CPU ---
echo "[4/6] Installing llama-cpp-python (CPU, ARM64)..."
CMAKE_ARGS="-DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS" \
    pip install llama-cpp-python --no-cache-dir

# --- Install remaining deps ---
echo "[5/6] Installing Python dependencies..."
pip install -r requirements.txt

# --- Install the package ---
echo "[6/6] Installing rag-pi package..."
pip install -e .

echo ""
echo "=========================================="
echo "  Setup complete!"
echo "=========================================="
echo ""
echo "To start the server:"
echo "  cd $PROJECT_DIR"
echo "  source venv/bin/activate"
echo "  python -m rag_pi.server"
echo ""
echo "Or with systemd (auto-start on boot):"
echo "  sudo cp rag_pi.service /etc/systemd/system/"
echo "  sudo systemctl daemon-reload"
echo "  sudo systemctl enable rag_pi"
echo "  sudo systemctl start rag_pi"
echo ""
echo "API: http://$(hostname -I | awk '{print $1}'):7860/api/chat"
echo "UI:  http://$(hostname -I | awk '{print $1}'):7860/"
echo ""
