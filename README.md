# MemoScribe

Local-first transcription of iPhone voice memos to text, running entirely on
your Mac. Audio never leaves the machine — [Whisper](https://github.com/openai/whisper)
runs on Apple Silicon via [`mlx-whisper`](https://github.com/ml-explore/mlx-examples/tree/main/whisper).

## Requirements

- macOS on Apple Silicon (M-series)
- Python 3.12+
- [`ffmpeg`](https://ffmpeg.org/) (used by Whisper to decode audio): `brew install ffmpeg`
- [`uv`](https://github.com/astral-sh/uv) for dependency management

## Usage

```bash
uv sync                # install dependencies
uv run python transcribe.py
```

Out of the box this transcribes a small synthetic fixture and writes the result
to `transcripts/`. To transcribe your own memo, point `AUDIO_PATH` in
[`transcribe.py`](transcribe.py) at your `.m4a` file. (A proper CLI argument is
a planned next step.)

The Whisper model is downloaded from Hugging Face on first run and cached for
later runs.

## Tests

```bash
uv run pytest
```

The test suite runs the real pipeline on a known fixture and checks the output
against a human-verified reference using Word Error Rate (WER) — a regression
guard that also serves as the project's first eval.

## License

[MIT](LICENSE)
