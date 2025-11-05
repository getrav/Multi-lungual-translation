#!/bin/bash

# Setup script for NVIDIA RTX 4090 transcription system

echo "🚀 Setting up Multilingual Multi-User Transcription System"
echo "==========================================================="

# Check if CUDA is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "❌ Error: nvidia-smi not found. Please install NVIDIA drivers."
    exit 1
fi

echo "✓ NVIDIA drivers detected"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Create virtual environment
echo ""
echo "📦 Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "✓ Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA support
echo ""
echo "📦 Installing PyTorch with CUDA 11.8 support..."
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Verify PyTorch CUDA
echo ""
echo "🔍 Verifying PyTorch CUDA installation..."
python3 << EOF
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
EOF

# Install other requirements
echo ""
echo "📦 Installing other dependencies..."
pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Get a HuggingFace token: https://huggingface.co/settings/tokens"
echo "3. Accept PyAnnote model conditions: https://huggingface.co/pyannote/speaker-diarization-3.1"
echo "4. Run the example: python examples/quick_start.py"
echo ""
echo "For WhisperX quick start:"
echo "  python examples/whisperx_example.py --audio your_audio.mp3"
echo ""
echo "For custom pipeline:"
echo "  python examples/custom_pipeline.py --audio your_audio.mp3"
