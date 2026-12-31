"""Shared fixtures.

Nothing here touches the network, a model, a GPU or ffmpeg: every test in this suite runs
anywhere pytest does. The engines that need a checkpoint are tested through their contract,
with a stub that returns a known waveform.
"""
import os
import sys

import numpy as np
import pytest

SR = 24000
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


class StubEngine:
    """Stands in for a speech engine: a known waveform, and a record of what it was asked to say."""

    voices = ["stub_male", "stub_female"]

    def __init__(self, seconds: float = 0.4, amplitude: float = 0.2, freq: float = 220.0):
        self.seconds, self.amplitude, self.freq = seconds, amplitude, freq
        self.calls: list[tuple[str, str]] = []

    def speak(self, text: str, voice: str = "stub_male") -> np.ndarray:
        self.calls.append((text, voice))
        n = int(SR * self.seconds)
        t = np.arange(n) / SR
        return (self.amplitude * np.sin(2 * np.pi * self.freq * t)).astype(np.float32)

    @property
    def texts(self) -> list[str]:
        return [t for t, _ in self.calls]


@pytest.fixture
def engine() -> StubEngine:
    return StubEngine()


@pytest.fixture
def make_asset(tmp_path):
    """Write a mono wav of known length and level, and return its path."""
    def make(name: str = "asset.wav", seconds: float = 1.0, amplitude: float = 0.5,
             freq: float = 440.0) -> str:
        import soundfile as sf
        t = np.arange(int(SR * seconds)) / SR
        path = tmp_path / name
        sf.write(path, (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32), SR)
        return str(path)
    return make


@pytest.fixture
def read_wav():
    def read(path):
        import soundfile as sf
        return sf.read(path, dtype="float32")
    return read
