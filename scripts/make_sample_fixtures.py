"""Write the golden fixtures `tests/test_speech_samples.py` compares against.

Run from the repo root:

    uv run --extra cpu --extra tts python scripts/make_sample_fixtures.py

It encodes one deterministic take through the server's own encoders and writes
the bytes to `tests/fixtures/`. A byte difference against those files is a
change in what the server delivers: report it, never regenerate the fixture to
make a test pass.
"""

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve()
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from test_speech_samples import RATE, sample_audio  # noqa: E402

from speakeasy import server  # noqa: E402

OUT = ROOT / "tests" / "fixtures"
FIXTURES = (("pcm", "speech_pcm.bin"), ("mp3", "speech_mp3.mp3"))


def main() -> None:
    audio = sample_audio()
    OUT.mkdir(parents=True, exist_ok=True)
    for fmt, name in FIXTURES:
        data, _ = server._encode(audio, fmt, RATE)
        (OUT / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes")


if __name__ == "__main__":
    main()
