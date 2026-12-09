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
