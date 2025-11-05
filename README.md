# Multilingual Multi-User Audio Transcription

Production-ready multilingual speech transcription with speaker diarization, optimized for **NVIDIA RTX 4090**.

## 🎯 Features

- **Multilingual Support**: 99 languages with automatic detection
- **Speaker Diarization**: Identify "who spoke when" with state-of-the-art accuracy
- **High Performance**: 70-100x realtime processing on RTX 4090
- **Multiple Output Formats**: Text, JSON, SRT, VTT
- **Production Ready**: Error handling, logging, and Docker support

## 🚀 Quick Start

### 1. Setup

```bash
# Run setup script
./setup.sh

# Or manual setup:
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

### 2. Get HuggingFace Token

1. Create account at https://huggingface.co
2. Get token at https://huggingface.co/settings/tokens
3. Accept PyAnnote terms at https://huggingface.co/pyannote/speaker-diarization-3.1

### 3. Run Transcription

**Quick Start (WhisperX):**
```bash
python examples/whisperx_example.py \
  --audio your_audio.mp3 \
  --hf-token YOUR_HF_TOKEN
```

**Custom Pipeline (More Control):**
```bash
python examples/custom_pipeline.py \
  --audio your_audio.mp3 \
  --hf-token YOUR_HF_TOKEN \
  --format json \
  --output result.json
```

## 📊 Performance on RTX 4090

| Task | Processing Time (1hr audio) | Speed |
|------|----------------------------|-------|
| Transcription (Whisper Large-v3) | ~30-60s | 60-120x realtime |
| Diarization (PyAnnote) | ~90s | ~40x realtime |
| **Total Pipeline** | **~1-2 minutes** | **~30-60x realtime** |

**VRAM Usage:**
- WhisperX: ~13GB
- Custom Pipeline: ~10-13GB
- Plenty of headroom on 24GB 4090

## 💡 Usage Examples

### Basic Usage

```python
from examples.custom_pipeline import MultilingualTranscriptionPipeline

# Initialize
pipeline = MultilingualTranscriptionPipeline(
    whisper_model="large-v3",
    device="cuda",
    compute_type="float16",
    hf_token="YOUR_TOKEN"
)

# Transcribe
segments = pipeline.transcribe("audio.mp3")

# Print results
for seg in segments:
    print(f"[{seg.speaker}] {seg.start:.2f}s: {seg.text}")
```

### Command Line Options

**WhisperX Example:**
```bash
# Auto-detect language
python examples/whisperx_example.py --audio meeting.mp3 --hf-token TOKEN

# Specify language
python examples/whisperx_example.py --audio meeting.mp3 --language en --hf-token TOKEN

# Fast processing (INT8)
python examples/whisperx_example.py --audio meeting.mp3 --compute-type int8 --hf-token TOKEN

# Save as SRT
python examples/whisperx_example.py --audio meeting.mp3 --format srt --output meeting.srt --hf-token TOKEN
```

**Custom Pipeline:**
```bash
# Specify speaker count
python examples/custom_pipeline.py \
  --audio meeting.mp3 \
  --min-speakers 2 \
  --max-speakers 4 \
  --hf-token TOKEN

# High accuracy (larger beam size)
python examples/custom_pipeline.py \
  --audio meeting.mp3 \
  --beam-size 10 \
  --hf-token TOKEN

# JSON output
python examples/custom_pipeline.py \
  --audio meeting.mp3 \
  --format json \
  --output result.json \
  --hf-token TOKEN
```

## 🏗️ Architecture

### Option 1: WhisperX (Recommended for Quick Start)

```
Audio Input
    ↓
Whisper Large-v3-Turbo → Transcription
    ↓
WAV2VEC2 Alignment → Word-level timestamps
    ↓
PyAnnote Diarization → Speaker labels
    ↓
Speaker-attributed Transcription
```

### Option 2: Custom Pipeline (Maximum Control)

```
Audio Input
    ↓
Faster-Whisper → Transcription (4x faster than OpenAI Whisper)
    ↓
PyAnnote Community-1 → Diarization (Latest 2025 model)
    ↓
Custom Merging → Word-level speaker assignment
    ↓
Structured Output (JSON, SRT, VTT)
```

## 🔧 Configuration

### GPU Optimization for RTX 4090

```python
# WhisperX
model = whisperx.load_model(
    "large-v3",
    device="cuda",
    compute_type="float16",  # or "int8" for 2x speed
)
result = model.transcribe(audio, batch_size=24)  # Large batch for 24GB VRAM

# Faster-Whisper
whisper = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16",
    num_workers=8  # Parallel decoding
)
```

### CUDA Optimizations

```python
import torch

# Enable TF32 for RTX 4090 (faster matmul)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Enable cuDNN benchmarking
torch.backends.cudnn.benchmark = True
```

## 📝 Output Formats

### Text Format
```
[SPEAKER_00] 0.50s - 3.20s: Hello, welcome to the meeting.
[SPEAKER_01] 3.50s - 6.80s: Thanks for having me.
```

### JSON Format
```json
[
  {
    "speaker": "SPEAKER_00",
    "start": 0.5,
    "end": 3.2,
    "text": "Hello, welcome to the meeting.",
    "confidence": 0.95
  }
]
```

### SRT Format (Subtitles)
```
1
00:00:00,500 --> 00:00:03,200
[SPEAKER_00] Hello, welcome to the meeting.

2
00:00:03,500 --> 00:00:06,800
[SPEAKER_01] Thanks for having me.
```

### WebVTT Format
```
WEBVTT

00:00:00.500 --> 00:00:03.200
<v SPEAKER_00>Hello, welcome to the meeting.

00:00:03.500 --> 00:00:06.800
<v SPEAKER_01>Thanks for having me.
```

## 🎨 Supported Languages

Whisper supports 99 languages including:

| Language | Code | Language | Code |
|----------|------|----------|------|
| English | en | Spanish | es |
| French | fr | German | de |
| Italian | it | Portuguese | pt |
| Russian | ru | Chinese | zh |
| Japanese | ja | Korean | ko |
| Arabic | ar | Hindi | hi |

Full list: https://github.com/openai/whisper#available-models-and-languages

## 📚 Model Information

### Whisper Models

| Model | Parameters | VRAM | Speed | Accuracy |
|-------|-----------|------|-------|----------|
| tiny | 39M | ~1GB | ~190x | Low |
| base | 74M | ~1GB | ~160x | Medium-Low |
| small | 244M | ~2GB | ~80x | Medium |
| medium | 769M | ~5GB | ~40x | Medium-High |
| large-v2 | 1550M | ~10GB | ~20x | High |
| large-v3 | 1550M | ~10GB | ~20x | Very High |
| turbo | 809M | ~6GB | ~60x | High |

*Speed estimates on RTX 4090

### PyAnnote Models

| Model | Release | DER | Notes |
|-------|---------|-----|-------|
| 3.1 | 2023 | ~12% | Stable, well-tested |
| community-1 | 2025 | ~10% | Latest, best performance |

## 🐳 Docker Support

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
CMD ["python", "examples/whisperx_example.py"]
```

Build and run:
```bash
docker build -t transcription .
docker run --gpus all -v $(pwd)/audio:/audio transcription --audio /audio/meeting.mp3
```

## 🔍 Troubleshooting

### CUDA Out of Memory
- Reduce batch size: `--batch-size 8`
- Use smaller model: `--model medium`
- Use INT8: `--compute-type int8`

### PyAnnote Authentication Error
- Get HuggingFace token: https://huggingface.co/settings/tokens
- Accept model terms: https://huggingface.co/pyannote/speaker-diarization-3.1

### Slow Processing
- Ensure CUDA is detected: `python -c "import torch; print(torch.cuda.is_available())"`
- Check GPU usage: `nvidia-smi`
- Update drivers if needed

## 📖 Documentation

- [Research Document](RESEARCH.md) - Comprehensive research on solutions
- [4090 Recommendations](NVIDIA_4090_RECOMMENDATION.md) - Detailed optimization guide
- [WhisperX Docs](https://github.com/m-bain/whisperX)
- [PyAnnote Docs](https://github.com/pyannote/pyannote-audio)

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

## 📄 License

This project uses:
- **Whisper**: MIT License
- **PyAnnote Community-1**: CC-BY-4.0
- **Faster-Whisper**: MIT License

See individual library licenses for details.

## 🙏 Acknowledgments

- OpenAI for Whisper
- PyAnnote team for speaker diarization
- Hugging Face for model hosting
- NVIDIA for CUDA and GPU support

## 🚦 Next Steps

1. ✅ Run `./setup.sh`
2. ✅ Get HuggingFace token
3. ✅ Test with sample audio
4. 📊 Benchmark on your data
5. 🚀 Deploy to production

## 💬 Support

- Issues: Create a GitHub issue
- Questions: Check documentation
- Updates: Watch repository for updates

---

Built with ❤️ for NVIDIA RTX 4090
