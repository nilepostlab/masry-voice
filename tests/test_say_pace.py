"""The pace argument on `say`, and engines that do not take one."""
import numpy as np

from masry_voice import say as say_mod, engines

class Echo:
    """Engine that records the pace it was called with and returns a fixed 1 s tone."""
    def __init__(self):
        self.speeds = []
    def speak(self, text, voice, speed=1.0):
        self.speeds.append(speed)
        return np.zeros(24000, dtype=np.float32)

def test_say_passes_the_pace_through():
    e = Echo()
    say_mod.say(e, "أهلاً", "arzcs_male", speed=1.1)
    assert e.speeds and all(s == 1.1 for s in e.speeds)

def test_say_default_pace_is_one():
    e = Echo()
    say_mod.say(e, "أهلاً", "arzcs_male")
    assert all(s == 1.0 for s in e.speeds)

def test_engine_without_speed_still_works():
    class Plain:
        def speak(self, text, voice):
            return np.zeros(2400, dtype=np.float32)
    from masry_voice.render import render_line
    w = render_line(Plain(), "أهلاً", "arzcs_male", speed=1.2)
    assert len(w) > 0

def test_voice_seed_is_stable_and_per_voice():
    assert engines.voice_seed("arzcs_male") == engines.voice_seed("arzcs_male")
    assert engines.voice_seed("arzcs_male") != engines.voice_seed("arzcs_female")
