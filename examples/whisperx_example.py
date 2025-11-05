#!/usr/bin/env python3
"""
WhisperX Example - Quick Start
Optimized for NVIDIA RTX 4090

This is the fastest way to get started with multilingual multi-user transcription.
"""

import argparse
import json
import time
import torch
import whisperx
from pathlib import Path


def check_gpu():
    """Verify GPU availability and specs"""
    if not torch.cuda.is_available():
        print("⚠️  Warning: CUDA not available. Running on CPU (will be slow)")
        return "cpu"

    device_name = torch.cuda.get_device_name(0)
    memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3

    print(f"✓ GPU detected: {device_name}")
    print(f"✓ GPU memory: {memory_gb:.2f} GB")

    return "cuda"


def transcribe_with_whisperx(
    audio_file: str,
    model_size: str = "large-v3",
    batch_size: int = 16,
    compute_type: str = "float16",
    language: str = None,
    hf_token: str = None
):
    """
    Transcribe audio with speaker diarization using WhisperX

    Args:
        audio_file: Path to audio file
        model_size: Whisper model size (tiny, base, small, medium, large-v2, large-v3)
        batch_size: Batch size for processing (increase for RTX 4090)
        compute_type: float16 or int8 (int8 is faster but slightly less accurate)
        language: Language code (None for auto-detection)
        hf_token: HuggingFace token for diarization

    Returns:
        dict: Transcription results with speaker labels
    """
    device = check_gpu()

    print(f"\n{'='*60}")
    print(f"Processing: {audio_file}")
    print(f"Model: {model_size}")
    print(f"Batch size: {batch_size}")
    print(f"Compute type: {compute_type}")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Step 1: Load Whisper model
    print("📥 Loading Whisper model...")
    step_start = time.time()
    model = whisperx.load_model(
        model_size,
        device=device,
        compute_type=compute_type,
        language=language
    )
    print(f"✓ Model loaded in {time.time() - step_start:.2f}s")

    # Step 2: Transcribe audio
    print("\n🎤 Transcribing audio...")
    step_start = time.time()
    audio = whisperx.load_audio(audio_file)
    result = model.transcribe(
        audio,
        batch_size=batch_size,
        language=language
    )
    transcription_time = time.time() - step_start
    print(f"✓ Transcription completed in {transcription_time:.2f}s")

    if "language" in result:
        print(f"✓ Detected language: {result['language']}")

    # Step 3: Align for word-level timestamps
    print("\n⏱️  Aligning for word-level timestamps...")
    step_start = time.time()
    model_a, metadata = whisperx.load_align_model(
        language_code=result.get("language", language or "en"),
        device=device
    )
    result = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        audio,
        device,
        return_char_alignments=False
    )
    print(f"✓ Alignment completed in {time.time() - step_start:.2f}s")

    # Step 4: Diarize speakers
    if hf_token:
        print("\n👥 Running speaker diarization...")
        step_start = time.time()
        diarize_model = whisperx.DiarizationPipeline(
            use_auth_token=hf_token,
            device=device
        )

        diarize_segments = diarize_model(
            audio_file,
            min_speakers=None,  # Auto-detect
            max_speakers=None   # Auto-detect
        )

        result = whisperx.assign_word_speakers(diarize_segments, result)
        print(f"✓ Diarization completed in {time.time() - step_start:.2f}s")
    else:
        print("\n⚠️  Skipping diarization (no HuggingFace token provided)")
        print("   Get token at: https://huggingface.co/settings/tokens")

    total_time = time.time() - start_time

    # Calculate audio duration
    import librosa
    audio_duration = librosa.get_duration(path=audio_file)
    realtime_factor = audio_duration / transcription_time if transcription_time > 0 else 0

    print(f"\n{'='*60}")
    print(f"✅ Processing complete!")
    print(f"Audio duration: {audio_duration:.2f}s")
    print(f"Processing time: {total_time:.2f}s")
    print(f"Transcription speed: {realtime_factor:.1f}x realtime")
    print(f"{'='*60}\n")

    return result


def format_output(result, output_format="text"):
    """Format transcription results"""
    if output_format == "json":
        return json.dumps(result, indent=2, ensure_ascii=False)

    elif output_format == "text":
        lines = []
        for segment in result.get("segments", []):
            speaker = segment.get("speaker", "UNKNOWN")
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            text = segment.get("text", "").strip()

            lines.append(f"[{speaker}] {start:.2f}s - {end:.2f}s: {text}")

        return "\n".join(lines)

    elif output_format == "srt":
        lines = []
        for i, segment in enumerate(result.get("segments", []), 1):
            speaker = segment.get("speaker", "UNKNOWN")
            start = segment.get("start", 0)
            end = segment.get("end", 0)
            text = segment.get("text", "").strip()

            start_time = format_srt_time(start)
            end_time = format_srt_time(end)

            lines.append(f"{i}")
            lines.append(f"{start_time} --> {end_time}")
            lines.append(f"[{speaker}] {text}")
            lines.append("")

        return "\n".join(lines)

    return str(result)


def format_srt_time(seconds):
    """Convert seconds to SRT time format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def main():
    parser = argparse.ArgumentParser(
        description="WhisperX Quick Start - Multilingual Multi-User Transcription"
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Path to audio file"
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3", "turbo"],
        help="Whisper model size (default: large-v3)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=24,
        help="Batch size (increase for RTX 4090, default: 24)"
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        choices=["float16", "int8"],
        help="Compute precision (float16: accurate, int8: faster)"
    )
    parser.add_argument(
        "--language",
        help="Language code (e.g., en, es, fr). Auto-detect if not specified"
    )
    parser.add_argument(
        "--hf-token",
        help="HuggingFace token for speaker diarization"
    )
    parser.add_argument(
        "--output",
        help="Output file path (default: stdout)"
    )
    parser.add_argument(
        "--format",
        default="text",
        choices=["text", "json", "srt"],
        help="Output format (default: text)"
    )

    args = parser.parse_args()

    # Check if audio file exists
    if not Path(args.audio).exists():
        print(f"❌ Error: Audio file not found: {args.audio}")
        return 1

    # Transcribe
    result = transcribe_with_whisperx(
        audio_file=args.audio,
        model_size=args.model,
        batch_size=args.batch_size,
        compute_type=args.compute_type,
        language=args.language,
        hf_token=args.hf_token
    )

    # Format output
    output_text = format_output(result, args.format)

    # Write or print output
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(output_text, encoding="utf-8")
        print(f"✓ Output saved to: {args.output}")
    else:
        print("\n" + "="*60)
        print("TRANSCRIPTION RESULTS")
        print("="*60 + "\n")
        print(output_text)

    return 0


if __name__ == "__main__":
    exit(main())
