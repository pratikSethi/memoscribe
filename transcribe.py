"""Transcribe one hardcoded voice memo and save the transcript to a text file.

Deliberately minimal — proves the audio -> text -> file pipeline works.
Generalizing this (CLI argument for any file) comes in a later step.
"""

from pathlib import Path

import mlx_whisper

# The audio file to transcribe. Defaults to the synthetic fixture so a fresh
# clone runs out of the box; point it at your own .m4a to transcribe a real memo.
# (A proper CLI argument replaces this hardcoded path in a later step.)
AUDIO_PATH = Path(__file__).parent / "tests" / "fixtures" / "synthetic_test_001.m4a"

# Where to save transcripts. Kept as its own setting so it is easy to point
# elsewhere later (another folder, or a different storage backend like S3).
OUTPUT_DIR = Path(__file__).parent / "transcripts"

# Which Whisper model to use. mlx-whisper downloads this from Hugging Face
# the first time (one-time cost) and caches it for future runs.
MODEL = "mlx-community/whisper-small-mlx"


def transcribe_audio(audio_path: Path) -> str:
    """Transcribe one audio file to text using Whisper on the GPU.

    The single source of truth for *how* audio becomes text — both main()
    and the test suite call this, so they exercise the same code path.
    """
    # mlx_whisper decodes the audio (via ffmpeg), runs Whisper on the GPU,
    # and returns a dict. The full transcript text is under the "text" key.
    result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=MODEL,
    )
    return result["text"].strip()


def save_transcript(text: str, audio_path: Path) -> Path:
    """Write the transcript next to its source name, return where it landed.

    This is the one spot that knows *where* transcripts go. Swapping the
    destination later (different folder, S3, ...) means changing only here.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / f"{audio_path.stem}.txt"
    output_path.write_text(text + "\n")
    return output_path


def main() -> None:
    transcript = transcribe_audio(AUDIO_PATH)
    output_path = save_transcript(transcript, AUDIO_PATH)
    print(f"Saved transcript to: {output_path}")


if __name__ == "__main__":
    main()
