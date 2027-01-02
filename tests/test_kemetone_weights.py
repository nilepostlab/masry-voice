"""A checkpoint that half-loads has to stop the engine, not speak with random weights.

KemeTone's checkpoint was saved with one weight-norm key shape and the installed Kokoro runtime
builds another, so the keys are remapped before loading and `load_state_dict(..., strict=False)` is
what makes the load work at all. The cost of that flag is that any parameter the remap misses keeps
its random initialisation and the model comes up sounding like noise — the failure this repository
already paid a night for. The tests below hold the loader to "all parameters or an error", and hold
the reference-voice load to a weights-only read (a pickle from a downloaded repo is code execution).
"""
import os

import pytest

from masry_voice import engines_open


class FakeModule:
    """A module-shaped object: a state dict, named parameters, and a load that records what it got."""

    def __init__(self, params: dict, buffers: dict | None = None):
        self.params = dict(params)
        self.buffers = dict(buffers or {})
        self.loaded = None

    def state_dict(self):
        return {**self.params, **self.buffers}

    def named_parameters(self):
        return list(self.params.items())

    def load_state_dict(self, state, strict=True):
        self.loaded = dict(state)


def test_a_full_remapped_load_is_accepted_and_remaps_the_keys():
    module = FakeModule({"conv.weight_g": "G", "conv.weight_v": "V"})
    sub = {"conv.parametrizations.weight.original0": "G2",
           "conv.parametrizations.weight.original1": "V2"}
    assert engines_open._load_verified(module, "block", sub) == 2
    assert module.loaded == {"conv.weight_g": "G2", "conv.weight_v": "V2"}


def test_a_parameter_the_remap_misses_is_an_error_not_a_random_weight():
    module = FakeModule({"conv.weight_g": "G", "conv.weight_v": "V", "conv.bias": "B"})
    sub = {"conv.parametrizations.weight.original0": "G2",
           "conv.parametrizations.weight.original1": "V2"}
    with pytest.raises(SystemExit) as exc:
        engines_open._load_verified(module, "block", sub)
    message = str(exc.value)
    assert "2 of 3" in message
    assert "conv.bias" in message
    assert "random initialisation" in message
    assert module.loaded is None, "a partial load must not be applied"


def test_an_absent_buffer_does_not_stop_the_load():
    """Buffers (running stats and the like) are not parameters: a checkpoint without them is fine."""
    module = FakeModule({"conv.weight_g": "G"}, buffers={"conv.num_batches_tracked": 7})
    assert engines_open._load_verified(module, "block", {"conv.weight_g": "G2"}) == 1
    assert module.loaded == {"conv.weight_g": "G2"}


def test_every_module_of_a_state_is_checked():
    """A state with two sub-modules fails if either one is short, and the message names it."""
    class Model:
        def __init__(self):
            self.a = FakeModule({"w": 1})
            self.b = FakeModule({"w": 1, "v": 1})

    model = Model()
    state = {"a": {"w": 9}, "b": {"w": 9}}
    with pytest.raises(SystemExit) as exc:
        for name, sub in state.items():
            engines_open._load_verified(getattr(model, name), name, sub)
    assert "b would load" in str(exc.value)


def test_the_reference_voice_is_read_weights_only():
    """`torch.load` without weights_only executes a pickle from a downloaded repository."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "src", "masry_voice", "engines_open.py")
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if '"kemetone.pt"' in line)
    call = "\n".join(lines[at:at + 3])
    assert "weights_only=True" in call, call
