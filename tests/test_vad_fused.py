# -*- coding: utf-8 -*-
import builtins
import contextlib
import sys
import types

import numpy as np
import pytest

import ffsubsync.speech_transformers as st
from ffsubsync.ffsubsync import make_parser


def _stub_factories(monkeypatch, webrtc_result, silero_result):
    """Replace the webrtc/silero detector factories with stubs returning fixed arrays."""
    monkeypatch.setattr(
        st, "_make_webrtcvad_detector", lambda *a, **k: (lambda seg: np.asarray(webrtc_result, dtype=float))
    )
    monkeypatch.setattr(
        st, "_make_silero_detector", lambda *a, **k: (lambda seg: np.asarray(silero_result, dtype=float))
    )


def test_fused_intersection_is_elementwise_min(monkeypatch):
    _stub_factories(monkeypatch, [1.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    detector = st._make_fused_detector(100, 48000, 0.0, "intersection")
    assert list(detector(b"")) == [1.0, 0.0, 0.0]


def test_fused_union_is_elementwise_max(monkeypatch):
    _stub_factories(monkeypatch, [1.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    detector = st._make_fused_detector(100, 48000, 0.0, "union")
    assert list(detector(b"")) == [1.0, 1.0, 0.0]


def test_fused_weighted_is_silero_heavy(monkeypatch):
    _stub_factories(monkeypatch, [1.0, 0.0], [0.0, 1.0])
    detector = st._make_fused_detector(100, 48000, 0.0, "weighted")
    # 0.6 * silero + 0.4 * webrtc
    assert np.allclose(detector(b""), [0.4, 0.6])


def test_fused_default_strategy_is_weighted(monkeypatch):
    _stub_factories(monkeypatch, [1.0], [0.0])
    detector = st._make_fused_detector(100, 48000, 0.0)
    assert np.allclose(detector(b""), [0.4])


def test_fused_clips_to_common_length(monkeypatch):
    _stub_factories(monkeypatch, [1.0, 1.0, 1.0], [1.0, 1.0])  # webrtc longer by one frame
    detector = st._make_fused_detector(100, 48000, 0.0, "union")
    assert len(detector(b"")) == 2


def test_fused_rejects_unknown_strategy():
    with pytest.raises(ValueError, match="unknown fused VAD strategy"):
        st._make_fused_detector(100, 48000, 0.0, "bogus")


@pytest.mark.parametrize("missing", ["torch", "silero_vad"])
def test_silero_raises_clear_error_when_dependency_missing(monkeypatch, missing):
    _stub_silero(monkeypatch, None)
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == missing:
            raise ImportError("No module named %r" % missing)
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=missing):
        st._make_silero_detector(100, 48000, 0.0)


def _stub_silero(monkeypatch, model):
    """Install a minimal fake torch, and a fake silero_vad that loads ``model``."""
    torch = types.ModuleType("torch")
    torch.FloatTensor = np.asarray
    torch.no_grad = contextlib.nullcontext
    silero_vad = types.ModuleType("silero_vad")
    silero_vad.load_silero_vad = lambda: model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "silero_vad", silero_vad)


def _strict_silero_model(window, frame_rate):
    """Like silero-vad, reject everything but 32 ms windows."""
    assert len(window) * 1000 == 32 * frame_rate
    return np.float64(np.abs(window).max() > 0.1)


@pytest.mark.parametrize("frame_rate", [8000, 16000, 32000, 48000])
def test_silero_window_size_and_timing(monkeypatch, frame_rate):
    _stub_silero(monkeypatch, _strict_silero_model)
    detector = st._make_silero_detector(100, frame_rate, 0.0)
    # 1 s of silence, 1 s of "speech", 1 s of silence
    audio = np.zeros(3 * frame_rate, dtype=np.int16)
    audio[frame_rate : 2 * frame_rate] = 1 << 14
    result = detector(audio.tobytes())
    assert len(result) == 300
    # transitions are accurate to one 32 ms model window
    assert np.all(result[:96] == 0.0)
    assert np.all(result[100:200] == 1.0)
    assert np.all(result[204:] == 0.0)


@pytest.mark.parametrize("num_frames", [0, 1, 479, 480, 481, 1536, 1537, 48000])
def test_silero_output_length(monkeypatch, num_frames):
    _stub_silero(monkeypatch, _strict_silero_model)
    detector = st._make_silero_detector(100, 48000, 0.0)
    result = detector(np.zeros(num_frames, dtype=np.int16).tobytes())
    assert len(result) == (num_frames + 479) // 480


@pytest.mark.parametrize("frame_rate", [0, 11025, 24000, 44100])
def test_silero_rejects_unsupported_frame_rate(monkeypatch, frame_rate):
    _stub_silero(monkeypatch, _strict_silero_model)
    with pytest.raises(ValueError, match="multiple of 16000"):
        st._make_silero_detector(100, frame_rate, 0.0)


def test_silero_applies_non_speech_label(monkeypatch):
    _stub_silero(monkeypatch, lambda window, frame_rate: np.float64(0.5))
    detector = st._make_silero_detector(100, 48000, 0.2)
    assert np.allclose(detector(np.zeros(4800, dtype=np.int16).tobytes()), 0.6)


@pytest.mark.parametrize(
    "vad", ["fused", "fused:weighted", "fused:intersection", "fused:union"]
)
def test_cli_accepts_fused_choices(vad):
    args = make_parser().parse_args(["movie.mkv", "--vad", vad])
    assert args.vad == vad


def test_cli_rejects_invalid_fused_choice():
    # --vad no longer uses argparse `choices` (in whisper mode it carries a model
    # path), so an invalid named choice is rejected by validate_args instead of
    # argparse at parse time.
    from ffsubsync.ffsubsync import validate_args

    args = make_parser().parse_args(["movie.mkv", "--vad", "fused:bogus"])
    with pytest.raises(ValueError, match="invalid --vad"):
        validate_args(args)
