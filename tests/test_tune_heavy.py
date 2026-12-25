"""Parts of the second version that need PyTorch and the zipformer package. Skipped where they are missing."""
import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if importlib.util.find_spec("zipformer") is None:
    pytest.skip("the zipformer package is not installed", allow_module_level=True)

from tune import recover, train  # noqa: E402


def test_every_weight_gets_its_name_back():
    rng = np.random.default_rng(0)
    state = {"named.bias": torch.from_numpy(rng.normal(size=5)), "table.weight": torch.from_numpy(rng.normal(size=(4, 7))),
             "edge.scale": torch.from_numpy(rng.normal(size=(2, 3, 5))), "down.bias": torch.from_numpy(rng.normal(size=2))}
    other = {k: torch.from_numpy(rng.normal(size=tuple(v.shape))) for k, v in state.items()}

    def stored(values):  # the way an export writes them
        return [("named.bias", values["named.bias"].numpy()), ("x1", values["table.weight"].numpy().T), ("x2", values["edge.scale"][0].numpy()),
                ("x3", values["edge.scale"][1].numpy()), ("x4", torch.softmax(values["down.bias"], 0).numpy().reshape(2, 1, 1))]

    found, how = recover.recover(stored(state), stored(other), state)
    assert how == {"named": 1, "turned": 1, "edge pairs": 2, "shares": 1}
    for name in ("named.bias", "table.weight", "edge.scale"):
        assert np.allclose(found[name], other[name].numpy())
    assert np.allclose(torch.softmax(torch.from_numpy(found["down.bias"]), 0), torch.softmax(other["down.bias"], 0))


def test_the_rate_rises_then_falls_to_a_tenth():
    values = [train.rate_at(s, 1000, 0.01) for s in range(1, 1001)]
    assert values[0] < 0.0015 and max(values) > 0.0095 and np.argmax(values) in range(98, 102)
    assert values[-1] == pytest.approx(0.001) and all(b <= a for a, b in zip(values[101:], values[102:]))


def test_chance_is_the_same_after_a_restart():
    train.seed_all(3, 17)
    first = torch.rand(3)
    train.seed_all(3, 18)
    assert not torch.equal(first, torch.rand(3))
    train.seed_all(3, 17)
    assert torch.equal(first, torch.rand(3))
