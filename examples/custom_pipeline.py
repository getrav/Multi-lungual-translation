#!/usr/bin/env python3
"""
Custom Pipeline Example - Maximum Control
Faster-Whisper + PyAnnote Community-1
Optimized for NVIDIA RTX 4090
"""

import argparse
import json
import time
import torch
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass

from faster_whisper import WhisperModel
from pyannote.audio import Pipeline
import torchaudio


@dataclass
class TranscriptionSegment:
    """Data class for transcription segment"""
    speaker: str
    start: float
    end: float
    text: str
    confidence: Optional[float] = None


class MultilingualTranscriptionPipeline:
    """
    Production-ready pipeline for multilingual multi-user transcription
    Optimized for NVIDIA RTX 4090
    """

    def __init__(
        self,
        whisper_model: str = "large-v3",
        diarization_model: str = "pyannote/speaker-diarization-3.1",
        device: str = "cuda",
        compute_type: str = "float16",
        hf_token: Optional[str] = None
    ):
        """
        Initialize the pipeline

        Args:
            whisper_model: Whisper model size
            diarization_model: PyAnnote model name
            device: 'cuda' or 'cpu'
            compute_type: 'float16', 'int8', or 'float32'
            hf_token: HuggingFace token for PyAnnote models
        """
        self.device = device
        self.compute_type = compute_type

        print(f"🔧 Initializing pipeline on {device}...")

        # Check GPU
        if device == "cuda" and torch.cuda.is_available():
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✓ VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        elif device == "cuda":
            print("⚠️  CUDA requested but not available, falling back to CPU")
            self.device = "cpu"

        # Load Faster-Whisper (CTranslate2 optimized)
        print(f"📥 Loading Faster-Whisper ({whisper_model})...")
        self.whisper = WhisperModel(
            whisper_model,
            device=self.device,
            compute_type=compute_type,
            num_workers=4,  # Parallel decoding
            download_root="./models/whisper"
        )

        # Load PyAnnote diarization
        print(f"📥 Loading PyAnnote ({diarization_model})...")
        if not hf_token:
            print("⚠️  No HuggingFace token provided. Diarization may fail.")
            print("   Get token at: https://huggingface.co/settings/tokens")
            print("   Accept terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")

        self.diarization = Pipeline.from_pretrained(
            diarization_model,
            use_auth_token=hf_token,
            cache_dir="./models/pyannote"
        )

        if self.device == "cuda":
            self.diarization = self.diarization.to(torch.device(self.device))

        print("✅ Pipeline initialized!\n")

    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        beam_size: int = 5,
        vad_filter: bool = True
    ) -> List[TranscriptionSegment]:
        """
        Transcribe audio with speaker diarization

        Args:
            audio_path: Path to audio file
            language: Language code (None for auto-detection)
            min_speakers: Minimum number of speakers
            max_speakers: Maximum number of speakers
            beam_size: Beam size for decoding (higher = more accurate but slower)
            vad_filter: Enable voice activity detection filter

        Returns:
            List of TranscriptionSegment objects
        """
        print(f"{'='*70}")
        print(f"Processing: {audio_path}")
        print(f"{'='*70}\n")

        start_time = time.time()

        # Step 1: Transcribe with Faster-Whisper
        print("🎤 Step 1/3: Transcribing audio...")
        step_start = time.time()

        segments, info = self.whisper.transcribe(
            audio_path,
            language=language,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=vad_filter,
            vad_parameters=dict(
                min_silence_duration_ms=500,
                threshold=0.5
            )
        )

        # Convert generator to list and extract data
        transcription_segments = []
        for segment in segments:
            transcription_segments.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text.strip(),
                "words": [
                    {
                        "start": word.start,
                        "end": word.end,
                        "word": word.word,
                        "probability": word.probability
                    }
                    for word in segment.words
                ] if segment.words else []
            })

        transcription_time = time.time() - step_start

        print(f"✓ Transcription completed in {transcription_time:.2f}s")
        print(f"✓ Detected language: {info.language} "
              f"(confidence: {info.language_probability:.2%})")
        print(f"✓ Found {len(transcription_segments)} segments")

        # Step 2: Speaker diarization
        print("\n👥 Step 2/3: Running speaker diarization...")
        step_start = time.time()

        diarization = self.diarization(
            audio_path,
            min_speakers=min_speakers,
            max_speakers=max_speakers
        )

        # Extract speaker segments
        speaker_segments = []
        speakers = set()
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
            speakers.add(speaker)

        diarization_time = time.time() - step_start
        print(f"✓ Diarization completed in {diarization_time:.2f}s")
        print(f"✓ Detected {len(speakers)} speakers: {', '.join(sorted(speakers))}")

        # Step 3: Merge transcription with diarization
        print("\n🔗 Step 3/3: Merging transcription with speaker labels...")
        step_start = time.time()

        result = self._merge_transcription_diarization(
            transcription_segments,
            speaker_segments
        )

        merge_time = time.time() - step_start
        print(f"✓ Merging completed in {merge_time:.2f}s")

        # Calculate performance metrics
        total_time = time.time() - start_time
        audio_duration = self._get_audio_duration(audio_path)
        realtime_factor = audio_duration / transcription_time if transcription_time > 0 else 0

        print(f"\n{'='*70}")
        print(f"✅ Processing complete!")
        print(f"Audio duration: {audio_duration:.2f}s")
        print(f"Total processing time: {total_time:.2f}s")
        print(f"Transcription speed: {realtime_factor:.1f}x realtime")
        print(f"{'='*70}\n")

        return result

    def _merge_transcription_diarization(
        self,
        transcription: List[Dict],
        speaker_segments: List[Dict]
    ) -> List[TranscriptionSegment]:
        """
        Merge word-level transcription with speaker diarization

        Strategy:
        - For each word, find the speaker active at that time
        - Group consecutive words from same speaker into segments
        """
        result = []

        for segment in transcription:
            if not segment.get("words"):
                # Fallback: segment-level matching
                speaker = self._find_speaker_at_time(
                    segment["start"],
                    speaker_segments
                )
                result.append(TranscriptionSegment(
                    speaker=speaker,
                    start=segment["start"],
                    end=segment["end"],
                    text=segment["text"]
                ))
            else:
                # Word-level speaker assignment
                current_speaker = None
                current_words = []
                current_start = None
                word_probabilities = []

                for word in segment["words"]:
                    # Find speaker at word midpoint
                    word_time = (word["start"] + word["end"]) / 2
                    speaker = self._find_speaker_at_time(
                        word_time,
                        speaker_segments
                    )

                    if speaker != current_speaker:
                        # Save previous segment
                        if current_words:
                            avg_confidence = (
                                sum(word_probabilities) / len(word_probabilities)
                                if word_probabilities else None
                            )
                            result.append(TranscriptionSegment(
                                speaker=current_speaker,
                                start=current_start,
                                end=current_words[-1]["end"],
                                text=" ".join(w["word"] for w in current_words),
                                confidence=avg_confidence
                            ))

                        # Start new segment
                        current_speaker = speaker
                        current_words = [word]
                        current_start = word["start"]
                        word_probabilities = [word.get("probability", 1.0)]
                    else:
                        current_words.append(word)
                        word_probabilities.append(word.get("probability", 1.0))

                # Add final segment
                if current_words:
                    avg_confidence = (
                        sum(word_probabilities) / len(word_probabilities)
                        if word_probabilities else None
                    )
                    result.append(TranscriptionSegment(
                        speaker=current_speaker,
                        start=current_start,
                        end=current_words[-1]["end"],
                        text=" ".join(w["word"] for w in current_words),
                        confidence=avg_confidence
                    ))

        return result

    def _find_speaker_at_time(
        self,
        time: float,
        speaker_segments: List[Dict]
    ) -> str:
        """Find which speaker is active at given timestamp"""
        for segment in speaker_segments:
            if segment["start"] <= time <= segment["end"]:
                return segment["speaker"]
        return "UNKNOWN"

    def _get_audio_duration(self, audio_path: str) -> float:
        """Get audio duration in seconds"""
        try:
            import librosa
            return librosa.get_duration(path=audio_path)
        except:
            # Fallback to torchaudio
            waveform, sample_rate = torchaudio.load(audio_path)
            return waveform.shape[1] / sample_rate


def format_output(
    segments: List[TranscriptionSegment],
    output_format: str = "text"
) -> str:
    """Format transcription results"""

    if output_format == "json":
        data = [
            {
                "speaker": seg.speaker,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text,
                "confidence": seg.confidence
            }
            for seg in segments
        ]
        return json.dumps(data, indent=2, ensure_ascii=False)

    elif output_format == "text":
        lines = []
        for seg in segments:
            confidence_str = f" ({seg.confidence:.2%})" if seg.confidence else ""
            lines.append(
                f"[{seg.speaker}] {seg.start:.2f}s - {seg.end:.2f}s{confidence_str}: "
                f"{seg.text}"
            )
        return "\n".join(lines)

    elif output_format == "srt":
        lines = []
        for i, seg in enumerate(segments, 1):
            start_time = format_srt_time(seg.start)
            end_time = format_srt_time(seg.end)

            lines.append(f"{i}")
            lines.append(f"{start_time} --> {end_time}")
            lines.append(f"[{seg.speaker}] {seg.text}")
            lines.append("")

        return "\n".join(lines)

    elif output_format == "vtt":
        lines = ["WEBVTT", ""]
        for seg in segments:
            start_time = format_vtt_time(seg.start)
            end_time = format_vtt_time(seg.end)

            lines.append(f"{start_time} --> {end_time}")
            lines.append(f"<v {seg.speaker}>{seg.text}")
            lines.append("")

        return "\n".join(lines)

    return str(segments)


def format_srt_time(seconds: float) -> str:
    """Convert seconds to SRT time format (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_time(seconds: float) -> str:
    """Convert seconds to WebVTT time format (HH:MM:SS.mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def main():
    parser = argparse.ArgumentParser(
        description="Custom Pipeline - Multilingual Multi-User Transcription"
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Path to audio file"
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: large-v3)"
    )
    parser.add_argument(
        "--compute-type",
        default="float16",
        choices=["float16", "int8", "float32"],
        help="Compute precision (default: float16)"
    )
    parser.add_argument(
        "--language",
        help="Language code (e.g., en, es, fr). Auto-detect if not specified"
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        help="Minimum number of speakers"
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        help="Maximum number of speakers"
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=5,
        help="Beam size for decoding (default: 5)"
    )
    parser.add_argument(
        "--hf-token",
        help="HuggingFace token for PyAnnote"
    )
    parser.add_argument(
        "--output",
        help="Output file path (default: stdout)"
    )
    parser.add_argument(
        "--format",
        default="text",
        choices=["text", "json", "srt", "vtt"],
        help="Output format (default: text)"
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use (default: cuda)"
    )

    args = parser.parse_args()

    # Check if audio file exists
    if not Path(args.audio).exists():
        print(f"❌ Error: Audio file not found: {args.audio}")
        return 1

    # Initialize pipeline
    pipeline = MultilingualTranscriptionPipeline(
        whisper_model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        hf_token=args.hf_token
    )

    # Transcribe
    segments = pipeline.transcribe(
        audio_path=args.audio,
        language=args.language,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        beam_size=args.beam_size
    )

    # Format output
    output_text = format_output(segments, args.format)

    # Write or print output
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(output_text, encoding="utf-8")
        print(f"✓ Output saved to: {args.output}")
    else:
        print("\n" + "="*70)
        print("TRANSCRIPTION RESULTS")
        print("="*70 + "\n")
        print(output_text)

    return 0


if __name__ == "__main__":
    exit(main())
