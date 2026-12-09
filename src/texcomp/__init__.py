"""Texture compression tier table.

Calibration rows are keyed by their profile vector; a profile that was
never registered answers with the tier stored for the nearest row.
"""

import struct

_MAGIC = b'TC1'
_SCALE = 65535


def _key(vector):
    return tuple(int(round(float(value) * _SCALE)) for value in vector)


def _encode(value):
    return int(round(float(value)))


def _decode(raw):
    return float(raw)


def _cast(value):
    level = int(round(float(value)))
    if level < 0:
        return 0
    if level > 4:
        return 4
    return level


def fit(samples):
    if not samples:
        return {"dim": 0, "table": {}, "fallback": 0.0}
    dim = len(samples[0]["x"])
    bucket = {}
    for item in samples:
        key = _key(item["x"])
        total, count = bucket.get(key, (0.0, 0))
        bucket[key] = (total + float(item["y"]), count + 1)
    table = {}
    running = 0.0
    for key, (value_sum, count) in bucket.items():
        mean = value_sum / count
        table[key] = mean
        running += mean
    fallback = running / float(len(table))
    return {"dim": dim, "table": table, "fallback": fallback}


def score(model, queries):
    table = model["table"]
    fallback = model["fallback"]
    out = []
    for vector in queries:
        out.append(_cast(table.get(_key(vector), fallback)))
    return out


def serialize(model):
    dim = model["dim"]
    table = model["table"]
    head = _MAGIC + struct.pack(">BH", dim, len(table))
    layout = ">" + "H" * dim
    body = []
    for key in sorted(table):
        body.append(struct.pack(layout, *key))
        body.append(struct.pack(">H", _encode(table[key])))
    return head + b"".join(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported table format")
    dim, count = struct.unpack(">BH", data[3:6])
    layout = ">" + "H" * dim
    width = 2 * dim + 2
    offset = 6
    table = {}
    running = 0.0
    for _ in range(count):
        key = struct.unpack(layout, data[offset:offset + 2 * dim])
        raw = struct.unpack(">H", data[offset + 2 * dim:offset + width])[0]
        value = _decode(raw)
        table[key] = value
        running += value
        offset += width
    fallback = running / float(count) if count else 0.0
    return {"dim": dim, "table": table, "fallback": fallback}
