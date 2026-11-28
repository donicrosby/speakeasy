"""Speech samples: a container carries the same bits as the raw pcm response.

Every 16-bit sample the server delivers comes from one quantiser, and a `wav`
or `flac` container carries those values rather than libsndfile's own float
scaling. The engines are faked, so the suite runs without a GPU and passes in
CI's no-extras job.
"""

import io
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

import speakeasy.server as server

STATIC = Path(server.__file__).parent / "static"
FIXTURES = Path(__file__).parent / "fixtures"
RATE = 24000


def sample_audio() -> np.ndarray:
    """One deterministic take, built to expose the quantiser.

    A plain sawtooth so the bytes do not depend on a maths library, with the
    special values at the head: 0.5 and -0.5 are an adjacent-step pair (scaling
    by 32767 lands on 16383, scaling by 32768 on 16384), and 1.0 / -1.0 are
    full scale.
    """
    n = RATE // 2
    ramp = np.arange(n, dtype=np.int64)
    audio = (((ramp % 400) - 200) / 200.0).astype(np.float32)
    audio[:6] = np.array([0.5, -0.5, 1.0, -1.0, 0.25, -0.25], dtype=np.float32)
    return audio


def quantised(audio: np.ndarray) -> np.ndarray:
    """What every delivered 16-bit sample must be: clip, scale, truncate."""
    return (np.clip(audio, -1, 1) * 32767).astype("<i2")


def _read_wav(body: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(body), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


class PresetVoice:
    def __init__(self, language):
        self.language = language


class SampleEngine:
    """A fake Reverb engine whose take is `sample_audio()`, whole or chunked."""

    name = "reverb-tts"
    sample_rate = RATE
    languages = ["de", "en"]

    def __init__(self):
        self._presets = {"de_female_standard": "de", "en_male_narrator_1": "en"}

    def presets(self):
        return [
            {"id": i, "language": lang, "transcript": ""}
            for i, lang in sorted(self._presets.items())
        ]

    def voice(self, preset_id):
        if preset_id not in self._presets:
            raise ValueError(f"unknown voice {preset_id!r}")
        return PresetVoice(self._presets[preset_id])

    def synthesize(self, text, voice, language, *, seed=None, speed=1.0):
        return sample_audio(), 0.1

    def synthesize_streaming(self, text, voice, language, *, seed=None, speed=1.0):
        yield sample_audio()


class StubStore:
    def __init__(self, voices=None):
        self._voices = voices or {}

    def exists(self, voice_id):
        return voice_id in self._voices

    def load(self, voice_id):
        return self._voices[voice_id]

    def ids(self):
        return sorted(self._voices)


@pytest.fixture(autouse=True)
def state_reset(monkeypatch):
    monkeypatch.setattr(server, "tts", None)
    monkeypatch.setattr(server, "voices_store", None)
    monkeypatch.setattr(server, "tts_state", "disabled")
    monkeypatch.setattr(server, "tts_error", None)
    yield


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(server, "whisper", None)
    monkeypatch.setattr(server, "moonshine", None)
    monkeypatch.setattr(server, "startup_error", None)
    monkeypatch.setattr(server.settings, "api_key", "")
    return TestClient(server.app)


@pytest.fixture()
def engine(monkeypatch):
    eng = SampleEngine()
    monkeypatch.setattr(server, "tts", eng)
    monkeypatch.setattr(server, "voices_store", StubStore())
    monkeypatch.setattr(server, "tts_state", "ready")
    return eng


def _speech(client, fmt):
    return client.post(
        "/v1/audio/speech",
        json={"model": "reverb-tts", "input": "Hi", "response_format": fmt},
    )


# --- the container carries the pcm samples ---------------------------------


def test_wav_samples_equal_pcm(client, engine):
    wav = _speech(client, "wav")
    pcm = _speech(client, "pcm")
    assert wav.status_code == pcm.status_code == 200

    decoded = _read_wav(wav.content)
    expected = np.frombuffer(pcm.content, dtype="<i2")
    assert np.array_equal(decoded, expected)
    # The shared values are the quantiser's, not libsndfile's float write.
    assert np.array_equal(expected, quantised(sample_audio()))


def test_flac_samples_equal_pcm(client, engine):
    flac = _speech(client, "flac")
    pcm = _speech(client, "pcm")
    assert flac.status_code == pcm.status_code == 200

    decoded, rate = sf.read(io.BytesIO(flac.content), dtype="int16")
    expected = np.frombuffer(pcm.content, dtype="<i2")
    assert rate == RATE
    assert np.array_equal(decoded.astype("<i2"), expected)
    assert np.array_equal(expected, quantised(sample_audio()))


def test_chunk_encoder_follows_rule():
    audio = sample_audio()
    expected = quantised(audio)

    wav_sink = io.BytesIO()
    server._encode_chunk(audio, "wav", RATE, wav_sink)
    assert np.array_equal(_read_wav(wav_sink.getvalue()), expected)

    flac_sink = io.BytesIO()
    server._encode_chunk(audio, "flac", RATE, flac_sink)
    decoded, rate = sf.read(io.BytesIO(flac_sink.getvalue()), dtype="int16")
    assert rate == RATE
    assert np.array_equal(decoded.astype("<i2"), expected)


# --- mp3 keeps its float input ---------------------------------------------


def test_mp3_unchanged(client, engine, monkeypatch):
    seen = []
    real = sf.SoundFile

    class Spy(real):
        def write(self, data, *args, **kwargs):
            seen.append(np.asarray(data).dtype)
            return super().write(data, *args, **kwargs)

    monkeypatch.setattr(server.sf, "SoundFile", Spy)

    r = _speech(client, "mp3")

    assert r.status_code == 200
    assert r.content[:3] == b"ID3" or (
        r.content[0] == 0xFF and (r.content[1] & 0xE0) == 0xE0
    )
    # libsndfile still receives the float array, never the quantised int16.
    assert seen
    assert all(np.issubdtype(dtype, np.floating) for dtype in seen)


# --- the probe is unchanged -------------------------------------------------


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_streaming_format_probe_still_only_pcm():
    assert server._STREAMING_FORMATS == ("pcm",)
    expected = 3 * int(RATE * 0.16)
    for fmt in server.SPEECH_FORMATS:
        decoded = server._probe_streaming_format(fmt, RATE, chunks=3)
        if fmt == "pcm":
            assert decoded == expected
        else:
            assert decoded != expected


# --- the page's stream download writer --------------------------------------


def _function_body(js: str, name: str) -> str:
    """The text of the top-level ``function name(...)`` up to its closing brace."""
    start = js.index(f"function {name}(")
    end = js.index("\n}", start)
    return js[start:end]


def test_page_wav_writer_both_signs():
    js = (STATIC / "app.js").read_text(encoding="utf-8")

    stream = _function_body(js, "encodeStreamWav")
    # Both signs scale by 0x8000; no 0x7fff is left on the stream path.
    assert stream.count("0x8000") == 1
    assert "0x7fff" not in stream

    # The microphone recording path keeps its writer: positive 0x7fff, negative
    # 0x8000, exactly as before.
    mic = _function_body(js, "encodeWav")
    assert "0x7fff" in mic
    assert "0x8000" in mic


def test_page_stream_download_calls_the_stream_writer():
    js = (STATIC / "app.js").read_text(encoding="utf-8")

    # The stream download builds its WAV Blob with the writer that scales both
    # signs exactly, not the microphone writer.
    stream = _function_body(js, "runSpeechStreaming")
    assert "encodeStreamWav(" in stream
    assert "encodeWav(" not in stream

    # The microphone recording writer keeps its whole statement, unchanged.
    mic = _function_body(js, "encodeWav")
    assert "view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);" in mic


# --- regression guards: the unchanged formats -------------------------------


def test_pcm_byte_identical(client, engine):
    r = _speech(client, "pcm")
    assert r.status_code == 200
    # The values built to expose the quantiser: 0.5, -0.5, 1.0, -1.0 and a
    # value whose two scalings differ all land exactly on the quantiser.
    assert np.array_equal(
        np.frombuffer(r.content, dtype="<i2"), quantised(sample_audio())
    )
    # A golden fixture recorded before the container change stays byte-identical.
    assert r.content == (FIXTURES / "speech_pcm.bin").read_bytes()


def test_mp3_byte_identical(client, engine):
    r = _speech(client, "mp3")
    assert r.status_code == 200
    assert r.content == (FIXTURES / "speech_mp3.mp3").read_bytes()
