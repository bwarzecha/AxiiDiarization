#!/usr/bin/env python3
"""POC: End-to-end diarization + transcription alignment.

Runs diarization pipeline, then a transcriber (Whisper or Parakeet) for
word-level timestamps, and combines them into speaker-attributed text.

Goal: Verify that diarization + transcription alignment produces usable
speaker-labeled transcripts, especially with the production transcriber
(Parakeet TDT v3).

Usage:
    # With Parakeet (production transcriber)
    .venv/bin/python3 eval/poc_transcript_attribution.py TestData/simple/akthc.wav

    # With Whisper for comparison
    .venv/bin/python3 eval/poc_transcript_attribution.py TestData/simple/akthc.wav --transcriber whisper

    # Both transcribers side-by-side
    .venv/bin/python3 eval/poc_transcript_attribution.py TestData/simple/akthc.wav --transcriber both
"""
import argparse
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

CLI = ".build/xcode/Build/Products/Release/DiarCLI"
SORTFORMER = "Models/sortformer_4spk_v21.mlpackage"
EMB_MODEL = "Models/wespeaker_resnet34.mlpackage"
WHISPER_MODEL = "mlx-community/whisper-small-mlx"
PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"


@dataclass
class DiarSegment:
    speaker: str
    start: float
    end: float


@dataclass
class Word:
    text: str
    start: float
    end: float
    speaker: str = ""


def run_diarization(wav_path: str) -> list[DiarSegment]:
    """Run DiarCLI and parse speaker segments from output."""
    cmd = [
        CLI, "run", wav_path,
        "--sortformer-model", SORTFORMER,
        "--emb-model", EMB_MODEL,
        "--window-duration", "15",
    ]
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=300,
    )
    segments = []
    for line in result.stdout.strip().split("\n"):
        match = re.match(
            r"\s+(SPEAKER_\d+):\s+([\d.]+)s\s+-\s+([\d.]+)s", line
        )
        if match:
            segments.append(DiarSegment(
                speaker=match.group(1),
                start=float(match.group(2)),
                end=float(match.group(3)),
            ))
    return segments


def run_whisper(wav_path: str) -> list[Word]:
    """Run Whisper and extract word-level timestamps."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        wav_path,
        word_timestamps=True,
        path_or_hf_repo=WHISPER_MODEL,
    )
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []):
            words.append(Word(
                text=w["word"],
                start=float(w["start"]),
                end=float(w["end"]),
            ))
    return words


def merge_tokens_to_words(tokens) -> list[Word]:
    """Merge SentencePiece sub-word tokens into full words.

    Parakeet tokens use leading space to mark word boundaries:
      ' The' ' wa' 'it' ' is' -> words: 'The', 'wait', 'is'
    """
    words = []
    current_text = ""
    current_start = 0.0
    current_end = 0.0

    for token in tokens:
        text = token.text
        if text.startswith(" ") and current_text:
            words.append(Word(
                text=current_text,
                start=current_start,
                end=current_end,
            ))
            current_text = text.lstrip()
            current_start = token.start
        elif not current_text:
            current_text = text.lstrip()
            current_start = token.start
        else:
            current_text += text

        current_end = token.end

    if current_text:
        words.append(Word(
            text=current_text,
            start=current_start,
            end=current_end,
        ))

    return words


def run_parakeet(wav_path: str) -> list[Word]:
    """Run Parakeet TDT v3 and extract word-level timestamps."""
    from parakeet_mlx import from_pretrained

    model = from_pretrained(PARAKEET_MODEL)
    result = model.transcribe(wav_path)
    return merge_tokens_to_words(result.tokens)


def assign_speakers(
    words: list[Word], segments: list[DiarSegment]
) -> list[Word]:
    """Assign each word to the speaker with most overlap."""
    for word in words:
        mid = (word.start + word.end) / 2
        best_speaker = "?"
        best_overlap = 0.0

        for seg in segments:
            overlap_start = max(word.start, seg.start)
            overlap_end = min(word.end, seg.end)
            overlap = max(0, overlap_end - overlap_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = seg.speaker

        # Fallback: nearest segment by midpoint
        if best_speaker == "?":
            min_dist = float("inf")
            for seg in segments:
                dist = min(abs(mid - seg.start), abs(mid - seg.end))
                if dist < min_dist:
                    min_dist = dist
                    best_speaker = seg.speaker

        word.speaker = best_speaker
    return words


def format_transcript(words: list[Word]) -> str:
    """Group consecutive same-speaker words into lines."""
    if not words:
        return ""

    lines = []
    current_speaker = words[0].speaker
    current_words = []
    line_start = words[0].start

    for word in words:
        if word.speaker != current_speaker:
            text = " ".join(current_words)
            if text:
                lines.append(
                    f"[{line_start:6.1f}s] {current_speaker}: {text}"
                )
            current_speaker = word.speaker
            current_words = [word.text]
            line_start = word.start
        else:
            current_words.append(word.text)

    text = " ".join(current_words)
    if text:
        lines.append(f"[{line_start:6.1f}s] {current_speaker}: {text}")

    return "\n".join(lines)


def compute_stats(
    words: list[Word], segments: list[DiarSegment]
) -> dict:
    """Compute alignment quality statistics."""
    unattributed = sum(1 for w in words if w.speaker == "?")
    speakers = set(w.speaker for w in words if w.speaker != "?")
    diar_speakers = set(s.speaker for s in segments)

    transitions = 0
    for i in range(1, len(words)):
        if words[i].speaker != words[i - 1].speaker:
            transitions += 1

    overlap_words = 0
    for word in words:
        mid = (word.start + word.end) / 2
        active = [s for s in segments if s.start <= mid <= s.end]
        if len(active) > 1:
            overlap_words += 1

    return {
        "total_words": len(words),
        "unattributed": unattributed,
        "speakers_in_transcript": len(speakers),
        "speakers_in_diarization": len(diar_speakers),
        "speaker_transitions": transitions,
        "overlap_words": overlap_words,
    }


def run_pipeline(
    audio_path: str,
    segments: list[DiarSegment],
    transcriber: str,
) -> None:
    """Run transcription + alignment for one transcriber."""
    print(f"\n--- {transcriber.upper()} ---")

    if transcriber == "parakeet":
        words = run_parakeet(audio_path)
    else:
        words = run_whisper(audio_path)

    print(f"  {len(words)} words")

    words = assign_speakers(words, segments)

    print("\n" + "=" * 70)
    print(f"SPEAKER-ATTRIBUTED TRANSCRIPT ({transcriber})")
    print("=" * 70 + "\n")
    print(format_transcript(words))

    stats = compute_stats(words, segments)
    print("\n" + "-" * 40)
    print(f"  Words: {stats['total_words']}, "
          f"Unattributed: {stats['unattributed']}, "
          f"Transitions: {stats['speaker_transitions']}, "
          f"Overlap words: {stats['overlap_words']}")


def main():
    parser = argparse.ArgumentParser(
        description="End-to-end diarization + transcription"
    )
    parser.add_argument("audio", help="Path to WAV file")
    parser.add_argument(
        "--transcriber", type=str, default="parakeet",
        choices=["parakeet", "whisper", "both"],
        help="Transcription backend (default: parakeet)"
    )
    args = parser.parse_args()

    audio_path = args.audio
    name = Path(audio_path).stem
    print(f"=== End-to-End: {name} ===\n")

    # Step 1: Diarization (shared)
    print("Running diarization...")
    segments = run_diarization(audio_path)
    print(f"  {len(segments)} segments, "
          f"{len(set(s.speaker for s in segments))} speakers")
    for seg in segments:
        print(f"    {seg.speaker}: {seg.start:.1f}s - {seg.end:.1f}s")

    # Step 2+3: Transcribe + align
    if args.transcriber == "both":
        run_pipeline(audio_path, segments, "parakeet")
        run_pipeline(audio_path, segments, "whisper")
    else:
        run_pipeline(audio_path, segments, args.transcriber)

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
