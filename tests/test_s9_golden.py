"""S9: the committed golden cases must be what the Python photo steps produce today, so the JavaScript tests
compare against the current pipeline (regenerate with scripts/make_golden_s9.py after a change)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_golden_cases_match_the_python_pipeline(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_golden_s9 as g
    monkeypatch.setattr(g, "OUT", tmp_path)
    g.main()
    fresh = json.loads((tmp_path / "cases.json").read_text())
    committed = json.loads((ROOT / "web/anthro-device/test/golden/cases.json").read_text())
    assert fresh == committed, "golden cases are stale: run python scripts/make_golden_s9.py"
    for c in fresh:
        golden = ROOT / "web/anthro-device/test/golden" / c["prob"]
        assert (tmp_path / c["prob"]).read_bytes() == golden.read_bytes()
