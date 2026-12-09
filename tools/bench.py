"""Deterministic benchmark for sec20-texture-compress-quality.

One stored profile at the requested scale: build the table, ship it, read it
back, answer the queries and compare both numbers with the thresholds.
"""

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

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


def _evaluate(seed, **options):
    workload = make_workload(seed, **options)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def _assert_balanced(seed, **options):
    quality, size = evaluate(seed, **options)
    assert quality >= QUALITY_MIN, "quality %.4f below %.4f for seed %s" % (quality, QUALITY_MIN, seed)
    assert size <= SIZE_MAX, "size %d above %d for seed %s" % (size, SIZE_MAX, seed)



SCENES = {
    "small": {'dim': 2, 'corpus': 60, 'nq': 32, 'replay': True},
    "large": {'dim': 5, 'corpus': 240, 'nq': 64},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=20)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
