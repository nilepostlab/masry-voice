"""The engine helpers that no test touched: the per-character seed, and the resampler.

Both were mutation survivors on 31 Dec 2026: `voice_seed` could return len(name) and the resampler
could be deleted outright, and 377 tests stayed green.
"""
import numpy as np

from masry_voice import engines
from masry_voice.render import SR


def test_every_character_in_the_cast_gets_its_own_seed():
    # a seed that only saw the name's length gave every five-letter character one random stream
    cast = ["Ahmed", "Ali", "Hassan", "Karim", "Mahmoud", "Mohammed", "Mostafa", "Ramy",
            "Shaker", "Tareq", "Yehia", "Youssef", "Hadeer", "Hanan", "Mariam", "Rana",
            "Sarah", "Yasmin", "Yara"]                     # the 19 voices the README promises
    seeds = [engines.voice_seed(name) for name in cast]
    assert len(set(seeds)) == len(seeds), "two characters share a seed"
    assert engines.voice_seed("Ahmed") == engines.voice_seed("Ahmed")


def test_resample_keeps_the_signal_and_changes_the_rate():
    one_khz = np.sin(2 * np.pi * 1000 * np.arange(44100) / 44100).astype(np.float32)
    out = engines.resample(one_khz, 44100, SR)
    assert len(out) == SR                                        # one second stays one second
    # a 1 kHz tone has 2000 zero crossings a second at any sample rate
    crossings = int(np.sum(np.diff(np.signbit(out))))
    assert abs(crossings - 2000) < 40, crossings
    assert engines.resample(one_khz, 44100, 44100) is one_khz     # nothing to do, nothing copied
