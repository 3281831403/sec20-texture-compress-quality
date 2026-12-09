"""Public acceptance tests for sec20-texture-compress-quality.

Each case builds the table, ships it, reads it back and answers fresh
queries through the restored copy; both thresholds are asserted together."""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "src"))

import texcomp as mod

QUALITY_MIN = 0.86
SIZE_MAX = 440
KIND = "class"
TOL = 0.2
LEVELS = 5


def _draw(rnd, dim, profile):
    if profile == "skew":
        return [rnd.random() ** 2 for _ in range(dim)]
    if profile == "triangular":
        return [(rnd.random() + rnd.random()) / 2.0 for _ in range(dim)]
    if profile == "bimodal":
        out = []
        for _ in range(dim):
            out.append(0.1 if rnd.random() < 0.5 else 0.9)
        return out
    return [rnd.random() for _ in range(dim)]


def _target(x):
    return int(min(LEVELS - 1, int((0.12 + 0.50 * x[0] + 0.30 * (1.0 - (2.0 * x[1] - 1.0) ** 2)) * LEVELS)))


def make_workload(seed, dim=4, corpus=180, nq=64, profile="base", replay=False):
    rnd = random.Random(seed)
    samples = []
    for _ in range(corpus):
        row = _draw(rnd, dim, profile)
        samples.append({"x": row, "y": _target(row)})
    if replay:
        queries = [list(item["x"]) for item in samples[:nq]]
    else:
        queries = [_draw(rnd, dim, profile) for _ in range(nq)]
    return {"samples": samples, "queries": queries, "truth": [_target(q) for q in queries]}


def quality_of(preds, truth):
    if not truth:
        return 1.0
    if KIND == "class":
        hit = sum(1 for pred, want in zip(preds, truth) if int(pred) == int(want))
        return hit / float(len(truth))
    error = sum(abs(float(pred) - float(want)) for pred, want in zip(preds, truth))
    return max(0.0, 1.0 - error / float(len(truth)) / TOL)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    for value in preds:
        if KIND == "class":
            assert isinstance(value, int) and not isinstance(value, bool), "answer must be a tier"
            assert 0 <= value < LEVELS, "answer out of range"
        else:
            assert isinstance(value, (int, float)) and not isinstance(value, bool), "answer must be numeric"
            assert math.isfinite(float(value)), "answer must be finite"
            assert -0.5 <= float(value) <= 1.5, "answer out of range"


def evaluate(seed, **options):
    workload = make_workload(seed, **options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **options):
    quality, size = evaluate(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)


def test_baseline_profiles():
    assert_balanced(seed=4001, dim=4, corpus=200, nq=64, profile="base")


def test_wider_feature_set():
    assert_balanced(seed=4002, dim=5, corpus=240, nq=64, profile="skew")


def test_six_features():
    assert_balanced(seed=4003, dim=6, corpus=280, nq=72, profile="triangular")


def test_three_features():
    assert_balanced(seed=4004, dim=3, corpus=160, nq=56, profile="base")


def test_roundtrip_is_deterministic():
    workload = make_workload(seed=4005, dim=5, corpus=220, nq=64, profile="base")
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored table must answer identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f" % (quality, QUALITY_MIN)
    assert len(data_first) <= SIZE_MAX, "size %d above %d" % (len(data_first), SIZE_MAX)

