import sys

import pytest

import ffsubsync.speech_transformers as st
from ffsubsync.constants import DEFAULT_FRAME_RATE, SAMPLE_RATE


@pytest.mark.parametrize("pcm_bytes", [0, 32000])
def test_audio_decode_surfaces_ffmpeg_failure(monkeypatch, pcm_bytes):
    transformer = _transformer(monkeypatch)
    # A partial PCM stream is not a successful decode.
    script = (
        "import sys; "
        f"sys.stdout.buffer.write(bytes({pcm_bytes})); "
        "sys.stderr.write('Stream map matches no streams\\n'); "
        "sys.exit(1)"
    )
    monkeypatch.setattr(
        transformer, "_build_ffmpeg_args", lambda _: [sys.executable, "-c", script]
    )

    with pytest.raises(
        ValueError, match=r"(?s)ffmpeg audio extraction failed.*Stream map"
    ):
        transformer.fit("ref.mkv")


def test_successful_empty_decode_keeps_no_speech_diagnostic(monkeypatch):
    transformer = _transformer(monkeypatch)
    monkeypatch.setattr(
        transformer, "_build_ffmpeg_args", lambda _: [sys.executable, "-c", "pass"]
    )

    with pytest.raises(ValueError, match="Unable to detect speech"):
        transformer.fit("ref.mkv")


def _transformer(monkeypatch):
    monkeypatch.setattr(
        st.ffmpeg, "probe", lambda *a, **kw: {"format": {"duration": 1}}
    )
    return st.VideoSpeechTransformer(
        vad="webrtc",
        sample_rate=SAMPLE_RATE,
        frame_rate=DEFAULT_FRAME_RATE,
        non_speech_label=0.0,
    )
