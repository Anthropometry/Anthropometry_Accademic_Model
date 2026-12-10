"""S9: the committed golden inputs must still give the committed results in Python, so the JavaScript tests
compare against the current pipeline (regenerate with scripts/make_golden_s9.py after a change).

Compares results, not the compressed files: gzip output differs between zlib versions (CI, 9 Dec 2026).
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "web/anthro-device/test/golden"


def test_golden_inputs_still_give_the_committed_results():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_golden_s9 as g
    cases = json.loads((GOLDEN / "cases.json").read_text())
    assert len(cases) == 10
    for c in cases:
        raw = gzip.decompress((GOLDEN / c["prob"]).read_bytes())
        p = np.frombuffer(raw, np.float32).reshape(c["h"], c["w"])
        tilt = None if c["tilt"] is None else (c["tilt"]["pitch"], c["tilt"]["roll"])
        got = g.expected(p, c["view"], c["bodym_side"], tilt)
        want = {k: c[k] for k in got}
        assert got == want, c["name"]


def _close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return a == b


def test_outline_feature_cases_are_current():
    """Stage 2 cases: the profile checksums and integers exactly, the features to 1e-9 (numpy versions)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_golden_s9 as g
    fresh = g.geometry_cases()
    committed = json.loads((GOLDEN / "geometry_cases.json").read_text())
    assert _close(fresh, committed), "geometry cases are stale: run python scripts/make_golden_s9.py"


def test_stage3_documents_are_valid_strict_json():
    """predict_cases.json (stage 3): browsers must parse it, and every document Python made is valid."""
    from anthro import output
    text = (GOLDEN / "predict_cases.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    doc = json.loads(text)
    assert doc["config"]["network"]["n_geo"] == 25
    refused = [c for c in doc["cases"] if c["error"]]
    assert refused and all(c["doc"] is None for c in refused)
    for c in doc["cases"]:
        if c["doc"]:
            full = {**c["doc"], "created_at": "2026-12-10T09:00:00Z", "model_version": "test"}
            assert output.validate(full) == [], c["person"]
