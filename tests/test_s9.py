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
    photos = tmp / "photos"
    photos.mkdir()
    from PIL import Image
    rng = np.random.default_rng(0)
    for i in range(2):
        Image.fromarray((rng.random((1600, 1200, 3)) * 255).astype("uint8")).save(photos / f"p{i}.jpg")
    summary = export_onnx.export_all(run["ckpt"], out, data_root=run["data"], n_check=4,
                                     pretrained_segmenter=False, photos=sorted(map(str, photos.iterdir())))
    return run, out, summary


def test_files_written_and_listed_in_manifest(exported):
    _, out, summary = exported
    names = {"bodym_r4.onnx", "bodym_r4.int8.onnx", "bodym_r4.fp16.onnx", "bodym_r4.int8cal.onnx",
             "segmenter.onnx", "segmenter.int8.onnx", "segmenter.fp16.onnx", "model_config.json"}
    assert names <= {p.name for p in out.iterdir()}
    manifest = json.loads((out / "MANIFEST.json").read_text())
    assert set(manifest["files"]) == names and "CC BY-NC 4.0" in manifest["licence"]
    assert manifest["use"]["model"] in names and manifest["use"]["segmenter"] in names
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
    text = (out / "model_config.json").read_text()
    assert "NaN" not in text and "Infinity" not in text          # browsers' JSON.parse refuses them
    conf = json.loads(text)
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


def test_small_versions_are_checked_and_the_smallest_passing_one_handed_over(exported):
    _, _, summary = exported
    assert summary["fp16_passes"] and summary["fp16_worst_cm"] <= export_onnx.FP16_WORST_LIMIT_CM
    assert summary["calibration_pairs"] > 0 and "int8cal_worst_cm" in summary
    assert summary["handover"][0] == "bodym_r4.int8cal.onnx"      # passes on the fake model: smallest
    assert summary["segmenter_photos_checked"] == 2


def test_nothing_small_is_handed_over_when_it_misses_the_limits(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from conftest import make_hybrid_run
    run = make_hybrid_run(tmp_path)
    for name in ("INT8_MEDIAN_LIMIT_CM", "INT8_WORST_LIMIT_CM", "FP16_WORST_LIMIT_CM"):
        monkeypatch.setattr(export_onnx, name, -1.0)
    s = export_onnx.export_all(run["ckpt"], tmp_path / "o", data_root=run["data"], n_check=3,
                               pretrained_segmenter=False)
    assert s["handover"][:2] == ["bodym_r4.onnx", "segmenter.onnx"]      # no photos: float segmenter
    assert s["segmenter_int8_passes"] is False and s["segmenter_int8_worst_iou"] is None


def test_strict_json_turns_nan_and_infinity_into_null():
    doc = {"a": float("nan"), "b": [1.0, float("inf"), np.float32("nan")], "c": np.array([1.0, np.nan]),
           "d": {"e": -np.inf, "f": "x"}, "g": (2, 3)}
    assert export_onnx.strict_json(doc) == {"a": None, "b": [1.0, None, None], "c": [1.0, None],
                                            "d": {"e": None, "f": "x"}, "g": [2, 3]}
    json.dumps(export_onnx.strict_json(doc), allow_nan=False)
