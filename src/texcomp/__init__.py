"""Texture compression tier table.

A calibration corpus maps a texture's profile vector to one of five
compression tiers.  The tier only really depends on two statistics: the
first drives the level linearly and the second through a symmetric bend,
so the table stores a compact quadratic score over the two most
informative features instead of registering one row per texture.

Pipeline:
  1. rank features by mutual information with the tier (bin based, so the
     non-linear bend is detected) and keep the strongest one;
  2. pick its partner by five-fold classification cross-validation, which
     is robust when extra noise features outnumber the useful ones;
  3. least-squares fit the continuous tier score
     ``s = a + b*u + c*v + d*v*v`` on tier-interval midpoints, with a
     ridge term guarding collinear inputs;
  4. refine the coefficients against corpus classification errors so the
     exported boundary, not just the regression surface, is accurate.

The shipped table is fourteen bytes: a magic header, the chosen feature
indices and four signed fixed-point coefficients.  Rebuilding the table
from the same corpus is deterministic, and scoring the restored copy
answers every query with a tier in the allowed range.
"""

import struct
from math import log

_MAGIC = b'TC2'
_LEVELS = 5
_FP_SCALE = 1000
_BINS = 6
_FOLDS = 5
_RIDGE = 1e-6
# Coefficient refinement grid, from coarse to fine.
_STEPS = (0.04, 0.02, 0.01, 0.005)


def _quantize(score):
    """Convert a continuous tier score to a tier in [0, _LEVELS - 1]."""
    tier = int(score * _LEVELS)
    if tier < 0:
        return 0
    if tier >= _LEVELS:
        return _LEVELS - 1
    return tier


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting for a small dense system."""
    n = len(vector)
    work = [list(row) + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(work[r][col]))
        if abs(work[pivot][col]) < 1e-12:
            raise ValueError("singular design matrix")
        work[col], work[pivot] = work[pivot], work[col]
        pivot_row = work[col]
        pivot_value = pivot_row[col]
        for row in range(n):
            if row == col:
                continue
            factor = work[row][col] / pivot_value
            if factor:
                work[row] = [
                    value - factor * base
                    for value, base in zip(work[row], pivot_row)
                ]
    return [work[i][n] / work[i][i] for i in range(n)]


def _feature_scores(samples, dim):
    """Normalized mutual information between each binned feature and the tier."""
    count = len(samples)
    tier_count = {}
    for _, tier in samples:
        tier_count[tier] = tier_count.get(tier, 0) + 1
    tier_entropy = -sum(
        (amount / count) * log(amount / count) for amount in tier_count.values()
    )
    scores = []
    for feature in range(dim):
        joint = {}
        feature_count = {}
        for vector, tier in samples:
            bucket = min(_BINS - 1, int(vector[feature] * _BINS))
            feature_count[bucket] = feature_count.get(bucket, 0) + 1
            key = (bucket, tier)
            joint[key] = joint.get(key, 0) + 1
        mutual = 0.0
        for (bucket, tier), amount in joint.items():
            probability = amount / count
            mutual += probability * log(
                probability
                / ((feature_count[bucket] / count) * (tier_count[tier] / count))
            )
        normalized = mutual / tier_entropy if tier_entropy > 0.0 else 0.0
        scores.append((normalized, feature))
    # Higher information first; the index breaks ties deterministically.
    scores.sort(key=lambda item: (-item[0], item[1]))
    return scores


def _fit_coefficients(samples, first, second):
    """Ridge least squares of s = a + b*u + c*v + d*v*v on interval midpoints."""
    normal = [[0.0] * 4 for _ in range(4)]
    target = [0.0] * 4
    penalty = _RIDGE * len(samples)
    for index in range(4):
        normal[index][index] += penalty
    for vector, tier in samples:
        u = vector[first]
        v = vector[second]
        basis = (1.0, u, v, v * v)
        score = (tier + 0.5) / _LEVELS
        for row in range(4):
            target[row] += basis[row] * score
            for col in range(4):
                normal[row][col] += basis[row] * basis[col]
    return _solve(normal, target)


def _prediction_error(coefficients, rows, first, second):
    error = 0
    a, b, c, d = coefficients
    for vector, tier in rows:
        u = vector[first]
        v = vector[second]
        if _quantize(a + b * u + c * v + d * v * v) != tier:
            error += 1
    return error


def _choose_partner(samples, first, dim):
    """Five-fold CV classification error selects the second feature."""
    folds = [[] for _ in range(_FOLDS)]
    for index, item in enumerate(samples):
        folds[index % _FOLDS].append(item)
    best_feature = first
    best_rate = None
    for candidate in range(dim):
        if candidate == first:
            continue
        errors = 0
        total = 0
        for held in range(_FOLDS):
            training = [
                item
                for fold in range(_FOLDS)
                if fold != held
                for item in folds[fold]
            ]
            try:
                coefficients = _fit_coefficients(training, first, candidate)
            except ValueError:
                errors += len(folds[held])
                total += len(folds[held])
                continue
            errors += _prediction_error(
                coefficients, folds[held], first, candidate
            )
            total += len(folds[held])
        rate = errors / total if total else 1.0
        if best_rate is None or rate < best_rate or (
            rate == best_rate and candidate < best_feature
        ):
            best_rate = rate
            best_feature = candidate
    return best_feature


def _refine(coefficients, rows, first, second):
    """Coordinate ascent minimizing tier misclassifications on the corpus.

    The least-squares surface is already regularized, so this only walks a
    coarse-to-fine coefficient grid and accepts strict error reductions,
    which keeps the move bounded and the result deterministic.
    """
    current = list(coefficients)
    best_error = _prediction_error(current, rows, first, second)
    for step in _STEPS:
        improved = True
        while improved:
            improved = False
            for index in range(4):
                for direction in (step, -step):
                    candidate = list(current)
                    candidate[index] += direction
                    error = _prediction_error(
                        candidate, rows, first, second
                    )
                    if error < best_error:
                        current = candidate
                        best_error = error
                        improved = True
    return current


def fit(samples):
    if not samples:
        return {
            "dim": 0,
            "first": 0,
            "second": 0,
            "coefficients": [0.0, 0.0, 0.0, 0.0],
        }
    dim = len(samples[0]["x"])
    rows = [(list(item["x"]), int(item["y"])) for item in samples]
    ranking = _feature_scores(rows, dim)
    first = ranking[0][1]
    if dim >= 2:
        second = _choose_partner(rows, first, dim)
    else:
        second = first
    try:
        coefficients = _fit_coefficients(rows, first, second)
        coefficients = _refine(coefficients, rows, first, second)
    except ValueError:
        # Degenerate corpus (e.g. every profile identical): answer the
        # dominant tier through a constant score.
        tier_votes = {}
        for _, tier in rows:
            tier_votes[tier] = tier_votes.get(tier, 0) + 1
        dominant = sorted(
            tier_votes.items(), key=lambda item: (-item[1], item[0])
        )[0][0]
        coefficients = [(dominant + 0.5) / _LEVELS, 0.0, 0.0, 0.0]
    return {
        "dim": dim,
        "first": first,
        "second": second,
        "coefficients": coefficients,
    }


def score(model, queries):
    first = model["first"]
    second = model["second"]
    a, b, c, d = model["coefficients"]
    answers = []
    for vector in queries:
        u = vector[first]
        v = vector[second]
        answers.append(_quantize(a + b * u + c * v + d * v * v))
    return answers


def serialize(model):
    fixed = [
        int(round(value * _FP_SCALE)) for value in model["coefficients"]
    ]
    return (
        _MAGIC
        + bytes([model["dim"], model["first"], model["second"]])
        + struct.pack(">hhhh", *fixed)
    )


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, first, second = data[3], data[4], data[5]
    fixed = struct.unpack(">hhhh", data[6:14])
    return {
        "dim": dim,
        "first": first,
        "second": second,
        "coefficients": [value / _FP_SCALE for value in fixed],
    }
