"""S9: ONNX export for the phone (fake data; the segmenter without downloaded weights)."""
import json

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from anthro import checkpoint, cli, export_onnx  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_hybrid_run
    tmp = tmp_path_factory.mktemp("s9")
    run = make_hybrid_run(tmp)
    out = tmp / "device"
    summary = export_onnx.export_all(run["ckpt"], out, data_root=run["data"], n_check=4,
                                     pretrained_segmenter=False)
    return run, out, summary


def test_files_written_and_listed_in_manifest(exported):
    _, out, summary = exported
    names = {"bodym_r4.onnx", "bodym_r4.int8.onnx", "segmenter.onnx", "segmenter.int8.onnx",
             "model_config.json"}
    assert names <= {p.name for p in out.iterdir()}
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert set(manifest["files"]) == names and "CC BY-NC 4.0" in manifest["licence"]
    assert all(len(v["sha256"]) == 64 for v in manifest["files"].values())


def test_fp32_matches_pytorch_on_real_inputs(exported):
    _, _, summary = exported
    assert summary["bodym_pairs_checked"] > 0
    assert summary["fp32_passes"] and summary["bodym_fp32_worst_cm"] <= export_onnx.FP32_LIMIT_CM


def test_int8_is_checked_in_cm(exported):
    _, _, summary = exported
    assert summary["int8_on"] == "BodyM Test-B pairs"
    assert summary["int8_median_cm"] <= summary["int8_worst_cm"]


def test_config_holds_everything_the_phone_needs(exported):
    run, out, _ = exported
    conf = json.loads((out / "model_config.json").read_text())
    _, cfg, *_ = checkpoint.load(run["ckpt"], "cpu")
    assert conf["network"]["img_h"] == cfg.img_h and conf["network"]["n_geo"] == cfg.n_geo
    for key in ("x_scaler", "y_scaler", "geo_fit", "ansur_formulas", "routing", "catalogue",
                "expected_errors"):
        assert conf[key], key
    assert "black_fitted" in conf["ansur_formulas"]


def test_segmenter_output_is_a_person_probability(exported):
    _, out, summary = exported
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out / "segmenter.onnx"), providers=["CPUExecutionProvider"])
    prob = sess.run(["person"], {"image": np.zeros((1, 3, 64, 48), np.float32)})[0]
    assert prob.shape == (1, 64, 48) and prob.min() >= 0 and prob.max() <= 1
    assert summary["segmenter_fp32_worst_prob"] < 1e-2


def test_random_inputs_alone_never_pass_int8(tmp_path):
    """Without BodyM the int8 check is not real, so it must not be reported as passing."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_hybrid_run
    run = make_hybrid_run(tmp_path)
    s = export_onnx.export_all(run["ckpt"], tmp_path / "o", pretrained_segmenter=False)
    assert s["int8_passes"] is False and "not a real check" in s["int8_on"]


def test_cli_refuses_a_missing_checkpoint(tmp_path):
    with pytest.raises((SystemExit, FileNotFoundError)):
        cli.main(["export-onnx", "--ckpt", str(tmp_path / "none.pt"), "--out-dir", str(tmp_path / "o")])
