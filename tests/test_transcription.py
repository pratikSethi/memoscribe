"""End-to-end transcription test, doubling as the first eval.

Runs the real pipeline (audio file -> Whisper on GPU -> text) on a known
fixture and checks the result against a human-verified reference transcript
using Word Error Rate (WER).

Why WER instead of an exact string match:
  - It compares *words*, ignoring punctuation/casing (jiwer normalization),
    which is what we care about — word correctness, not commas.
  - It survives model swaps: a different-but-equally-good model produces
    slightly different text yet still scores low WER, so this test guards
    against regressions WITHOUT failing every time we change models.

Honest caveat: this fixture is clean, single-speaker audio, so WER will look
great here. The real signal from WER appears later on harder audio. For now
this is a regression guard and the scaffold our eval grows from.
"""

from pathlib import Path

import jiwer

from transcribe import transcribe_audio

# Synthetic fixture: generated with macOS `say` (voice "Samantha") so no real
# human voice is committed to the repo, and the spoken script is known exactly
# — making the reference transcript truly authoritative. Regenerate with:
#   say -v Samantha -o /tmp/m.aiff "<the reference text>"
#   ffmpeg -y -i /tmp/m.aiff -c:a aac -ac 1 -ar 48000 tests/fixtures/synthetic_test_001.m4a
FIXTURES = Path(__file__).parent / "fixtures"
AUDIO = FIXTURES / "synthetic_test_001.m4a"
REFERENCE = FIXTURES / "synthetic_test_001.reference.txt"

# Maximum allowed Word Error Rate. 0.10 = up to 10% of words may differ.
# Generous enough to tolerate model-to-model wording drift, tight enough to
# catch a genuinely broken pipeline or a much worse model.
MAX_WER = 0.10

# Normalization applied to BOTH reference and result before comparing, so
# punctuation and casing don't count as errors — only the words do.
NORMALIZE = jiwer.Compose(
    [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)


def test_transcription_matches_reference_within_wer():
    reference = REFERENCE.read_text().strip()
    result = transcribe_audio(AUDIO)

    wer = jiwer.wer(
        reference,
        result,
        reference_transform=NORMALIZE,
        hypothesis_transform=NORMALIZE,
    )

    assert wer <= MAX_WER, (
        f"WER {wer:.2%} exceeded the {MAX_WER:.0%} threshold.\n"
        f"  reference: {reference!r}\n"
        f"  result:    {result!r}"
    )
