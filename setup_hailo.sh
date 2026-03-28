#!/bin/bash
# =============================================================================
# Hailo AI HAT+ 2 Setup — Raspberry Pi 5 + Ubuntu 24.04
# =============================================================================
# Builds and installs HailoRT v5.1.1 + hailo-ollama from source.
# All components MUST be v5.1.1 (driver, firmware, library, model zoo).
#
# Run AFTER setup.sh:  chmod +x setup_hailo.sh && ./setup_hailo.sh
# =============================================================================

set -e

HAILO_VERSION="5.1.1"

echo "=========================================="
echo "  Hailo AI HAT+ 2 Setup (v${HAILO_VERSION})"
echo "  Raspberry Pi 5 — Ubuntu 24.04"
echo "=========================================="

# --- Check if running on Pi 5 ---
if ! grep -q "Raspberry Pi 5" /proc/device-tree/model 2>/dev/null; then
    echo "WARNING: This doesn't appear to be a Raspberry Pi 5."
    read -p "Continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# --- Step 1: Prerequisites ---
echo "[1/6] Installing build prerequisites..."
sudo apt update && sudo apt install -y \
    build-essential dkms linux-headers-raspi \
    python3-pip python3-venv python3-dev cmake git \
    pkg-config libopenblas-dev liblapack-dev wget curl

# --- Step 2: Build PCIe Driver ---
echo "[2/6] Building PCIe driver v${HAILO_VERSION}..."
cd ~
if [ ! -d "hailort-drivers-${HAILO_VERSION}" ]; then
    git clone --depth 1 --branch v${HAILO_VERSION} \
        https://github.com/hailo-ai/hailort-drivers.git hailort-drivers-${HAILO_VERSION}
fi
cd ~/hailort-drivers-${HAILO_VERSION}/linux/pcie
sudo make all
sudo make install

# --- Step 3: Firmware ---
echo "[3/6] Installing firmware v${HAILO_VERSION}..."
cd ~/hailort-drivers-${HAILO_VERSION}
bash download_firmware_hailo10h.sh
sudo mkdir -p /lib/firmware/hailo/hailo10h
sudo cp ~/hailort-drivers-${HAILO_VERSION}/hailo10h_fw_${HAILO_VERSION}/* /lib/firmware/hailo/hailo10h/

# --- Step 4: Build HailoRT Library ---
echo "[4/6] Building HailoRT library v${HAILO_VERSION}..."
cd ~
if [ ! -d "hailort-${HAILO_VERSION}" ]; then
    git clone --depth 1 --branch v${HAILO_VERSION} \
        https://github.com/hailo-ai/hailort.git hailort-${HAILO_VERSION}
fi
cd ~/hailort-${HAILO_VERSION}
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
sudo make -C ~/hailort-${HAILO_VERSION}/build install
sudo ldconfig

# --- Step 5: Load kernel module ---
echo "[5/6] Loading kernel module..."
sudo depmod -a
sudo modprobe hailo1x_pci
sudo chmod 666 /dev/hailo0

# Persistent across reboots
echo "hailo1x_pci" | sudo tee /etc/modules-load.d/hailo.conf
sudo cp ~/hailort-drivers-${HAILO_VERSION}/linux/pcie/51-hailo-udev.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules

echo ""
echo "Verifying Hailo device..."
hailortcli fw-control identify || echo "WARNING: Device not detected. Check HAT+ 2 connection."
echo ""

# --- Step 6: Install hailo-ollama ---
echo "[6/6] Installing hailo-ollama (GenAI Model Zoo v${HAILO_VERSION})..."
wget -q https://dev-public.hailo.ai/2025_12/Hailo10/hailo_gen_ai_model_zoo_${HAILO_VERSION}_arm64.deb \
    -O /tmp/hailo_genai.deb
sudo dpkg -i /tmp/hailo_genai.deb

echo ""
echo "=========================================="
echo "  Hailo Setup Complete!"
echo "=========================================="
echo ""
echo "Available hailo-ollama models:"
echo "  qwen2.5-instruct:1.5b        general purpose"
echo "  qwen2.5-coder:1.5b           code generation"
echo "  deepseek_r1_distill_qwen:1.5b reasoning"
echo "  llama3.2:3b                   Llama 3.2"
echo ""
echo "Quick test:"
echo "  hailo-ollama &"
echo "  curl -X POST http://localhost:8000/api/pull \\"
echo "    -H 'Content-Type: application/json' \\"
echo "    -d '{\"model\": \"qwen2.5-instruct:1.5b\", \"stream\": true}'"
echo ""
echo "Start RAG Pi (auto-detects hailo-ollama at :8000):"
echo "  cd ~/test && source venv/bin/activate"
echo "  python -m rag_pi.server"
echo ""
echo "After reboot:"
echo "  sudo modprobe hailo1x_pci && sudo chmod 666 /dev/hailo0"
echo "  hailo-ollama &"
echo "  cd ~/test && source venv/bin/activate && python -m rag_pi.server"
echo ""
