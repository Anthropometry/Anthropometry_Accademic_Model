"""S9: export the trained model and the phone-sized cutting-out tool to ONNX, plus one config and a manifest.

What it writes (into a folder on Drive, never the repository: D-014):

* `bodym_r4.onnx` (+ `bodym_r4.int8.onnx`): the photo network. Inputs `x` (1, 5, H, W: front mask, side
  mask, height, weight, sex) and `g` (1, 25: outline features); output `z` (1, 14), standardised;
  `model_config.json` holds the scaler that turns it into cm.
* `segmenter.onnx` (+ `segmenter.int8.onnx`): DeepLabV3-MobileNetV3 (D-055). Input `image` (1, 3, H, W),
  RGB 0-255 as float; output `person` (1, H, W), the probability of "person". Normalisation and softmax are
  inside the graph so the JavaScript side only resizes and thresholds.
* `model_config.json`: everything else the phone needs as plain numbers: network settings, scalers,
  measurement order, outline-feature fit (`geo_fit`), typical-weight fit, BodyM side direction, expected
  errors (Test-B), ANSUR formulas (incl. Black-fitted), routing, catalogue and the output schema id.
* `MANIFEST.json`: sha256 and size of each file, licence, model version.

Why these choices:

* ONNX Runtime Web runs both models on the phone (D-055): one runtime, no second conversion.
* The legacy TorchScript exporter (`dynamo=False`): it needs no extra package (`onnxscript`) and handles the
  ResNet and DeepLab graphs used here.
* int8 by dynamic quantisation, checked in cm against the float model; the float file is kept as the fallback
  when int8 misses the limits in the S9 spec.
* Every export is checked: ONNX against PyTorch on random inputs (graph equivalence) and, when BodyM is
  given, on real Test-B pairs through `predict.model_inputs`, the exact inputs the app will produce.

Challenges: none yet (first version, 8 Dec 2026).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import __version__, catalog, checkpoint
from .config import MEASUREMENTS

LICENCE = ("Trained on BodyM (Amazon), CC BY-NC 4.0: non-commercial use only, with attribution. "
           "ANSUR II formulas: US Army public release.")
FP32_LIMIT_CM = 0.05           # S9 acceptance: ONNX fp32 vs PyTorch, worst case
INT8_MEDIAN_LIMIT_CM = 0.3     # S9 acceptance: int8 vs PyTorch, median
INT8_WORST_LIMIT_CM = 1.0      # S9 acceptance: int8 vs PyTorch, worst case
VOC_PERSON = 15                # "person" in the COCO-with-VOC-labels weights


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray | torch.Tensor):
        return np.asarray(o).tolist()
    raise TypeError(f"not JSON-serialisable: {type(o).__name__}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _quantize(src: Path, dst: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)


def _session(path: Path):
    import onnxruntime as ort
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------------------------- photo network

class _Net(torch.nn.Module):
    """Fixed two-input signature for export, whatever the network kind."""

    def __init__(self, net, n_geo: int):
        super().__init__()
        self.net, self.n_geo = net, n_geo

    def forward(self, x, g):
        from .model import forward
        return forward(self.net, x, g)


def export_network(ckpt, out_dir) -> tuple[Path, dict]:
    """Writes `bodym_r4.onnx` and returns its path and the loaded checkpoint dictionary."""
    net, cfg, xs, ys, ck = checkpoint.load(ckpt, "cpu")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 5, cfg.img_h, cfg.img_w)
    g = torch.zeros(1, cfg.n_geo)
    path = out / "bodym_r4.onnx"
    torch.onnx.export(_Net(net, cfg.n_geo).eval(), (x, g), str(path), input_names=["x", "g"],
                      output_names=["z"],
                      dynamic_axes={"x": {0: "batch"}, "g": {0: "batch"}, "z": {0: "batch"}},
                      opset_version=17, dynamo=False)
    return path, ck


def network_gap_cm(ckpt, onnx_path, inputs: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Per input pair, the largest |ONNX - PyTorch| over the 14 measurements, in cm."""
    net, cfg, xs, ys, ck = checkpoint.load(ckpt, "cpu")
    sess = _session(onnx_path)
    gaps = []
    from .model import forward
    for x, g in inputs:
        with torch.no_grad():
            zt = forward(net, torch.from_numpy(x), torch.from_numpy(g)).numpy()
        feeds = {"x": x.astype(np.float32)}
        if "g" in {i.name for i in sess.get_inputs()}:
            feeds["g"] = g.astype(np.float32)
        zo = sess.run(["z"], feeds)[0]
        gaps.append(float(np.abs(ys.decode(zo) - ys.decode(zt)).max()))
    return np.asarray(gaps)


def random_inputs(cfg, n: int = 8, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = (rng.random((1, 5, cfg.img_h, cfg.img_w)) > 0.5).astype(np.float32)
        x[:, 2:] = rng.normal(size=(1, 3, 1, 1))
        out.append((x, rng.normal(size=(1, cfg.n_geo)).astype(np.float32)))
    return out


def bodym_inputs(ckpt, data_root, n: int = 50) -> list[tuple[np.ndarray, np.ndarray]]:
    """Real network inputs for n Test-B pairs, built exactly as the prediction path builds them."""
    from .data import load_split
    from .geometry import GeometryError
    from .predict import PredictError, model_inputs
    _, cfg, xs, _, ck = checkpoint.load(ckpt, "cpu")
    tb = load_split(data_root, "testB").head(n)
    root = Path(data_root) / "testB"
    out, skipped = [], 0
    for r in tb.itertuples(index=False):
        person = {"height_cm": float(r.height_cm), "weight_kg": float(r.weight_kg),
                  "sex": str(r.gender).lower()}
        try:
            x, g, _, _ = model_inputs(cfg, xs, ck, root / "mask" / f"{r.photo_id}.png",
                                      root / "mask_left" / f"{r.photo_id}.png", person)
        except (PredictError, GeometryError):
            skipped += 1        # a pair the predictor refuses is not a test case
            continue
        out.append((x.numpy().astype(np.float32), g.numpy().astype(np.float32)))
    return out


# ------------------------------------------------------------------------------------------------- segmenter

class _Seg(torch.nn.Module):
    """RGB 0-255 in, person probability out; normalisation and softmax inside the graph."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, image):
        logits = self.model((image - self.mean) / self.std)["out"]
        return torch.softmax(logits, dim=1)[:, VOC_PERSON]


def segmenter_model(pretrained: bool = True):
    from torchvision.models.segmentation import (
        DeepLabV3_MobileNet_V3_Large_Weights,
        deeplabv3_mobilenet_v3_large,
    )
    w = DeepLabV3_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1 if pretrained else None
    m = deeplabv3_mobilenet_v3_large(weights=w, weights_backbone=None, aux_loss=None if pretrained else False)
    return _Seg(m.eval()).eval(), (str(w) if w else "untrained")


def export_segmenter(out_dir, pretrained: bool = True,
                     size: tuple[int, int] = (512, 384)) -> tuple[Path, str]:
    seg, name = segmenter_model(pretrained)
    path = Path(out_dir) / "segmenter.onnx"
    torch.onnx.export(seg, torch.zeros(1, 3, *size), str(path), input_names=["image"],
                      output_names=["person"],
                      dynamic_axes={"image": {0: "batch", 2: "h", 3: "w"},
                                    "person": {0: "batch", 1: "h", 2: "w"}},
                      opset_version=17, dynamo=False)
    return path, name


def segmenter_gap(pretrained: bool, onnx_path, size=(512, 384), seed: int = 0) -> float:
    """Largest |ONNX - PyTorch| person probability on a random image."""
    seg, _ = segmenter_model(pretrained)
    img = np.random.default_rng(seed).uniform(0, 255, (1, 3, *size)).astype(np.float32)
    with torch.no_grad():
        pt = seg(torch.from_numpy(img)).numpy()
    ox = _session(onnx_path).run(["person"], {"image": img})[0]
    return float(np.abs(pt - ox).max())


# ------------------------------------------------------------------------------------------ config, manifest

def model_config(ck: dict, report: dict | None, ansur: dict | None, routing: dict | None,
                 segmenter_name: str) -> dict:
    cfg = ck["config"]
    extra = ck.get("extra") or {}
    return {
        "format": "anthro-device-config/1",
        "model_version": extra.get("model_name") or "r4",
        "package_version": __version__,
        "output_schema": "anthro-output/1",
        "catalogue_version": catalog.version(),
        "network": {"img_h": cfg["img_h"], "img_w": cfg["img_w"], "n_geo": cfg.get("n_geo", 0),
                    "channels": ["front", "side", "height", "weight", "male"], "output": list(MEASUREMENTS)},
        "x_scaler": ck["x_scaler"],
        "y_scaler": ck["y_scaler"],
        "geo_fit": ck.get("geo_fit"),
        "typical_weight": extra.get("typical_weight"),
        "bodym_side": extra.get("bodym_side"),
        "expected_errors": (report or {}).get("testB"),
        "ansur_formulas": ansur,
        "routing": routing,
        "catalogue": catalog.by_code(),
        "segmenter": {"name": segmenter_name, "output": "person probability", "threshold": 0.5},
    }


def write_manifest(out_dir, files: list[str], model_version: str) -> dict:
    out = Path(out_dir)
    manifest = {
        "model_version": model_version,
        "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "licence": LICENCE,
        "files": {n: {"sha256": _sha256(out / n), "bytes": (out / n).stat().st_size} for n in files},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def export_all(ckpt, out_dir, data_root=None, report=None, ansur=None, routing=None, n_check: int = 50,
               pretrained_segmenter: bool = True, quantize: bool = True) -> dict:
    """The whole S9 package. Returns a summary with every check (numbers only)."""
    from importlib.resources import files as pkg_files
    out = Path(out_dir)
    net_path, ck = export_network(ckpt, out)
    _, cfg, *_ = checkpoint.load(ckpt, "cpu")
    summary: dict = {"files": {}}
    checks = random_inputs(cfg)
    summary["random_fp32_worst_cm"] = round(float(network_gap_cm(ckpt, net_path, checks).max()), 4)
    real = bodym_inputs(ckpt, data_root, n_check) if data_root else []
    summary["bodym_pairs_checked"] = len(real)
    if real:
        summary["bodym_fp32_worst_cm"] = round(float(network_gap_cm(ckpt, net_path, real).max()), 4)
    names = [net_path.name]
    if quantize:
        q = out / "bodym_r4.int8.onnx"
        _quantize(net_path, q)
        gaps = network_gap_cm(ckpt, q, real or checks)
        summary["int8_median_cm"] = round(float(np.median(gaps)), 3)
        summary["int8_worst_cm"] = round(float(gaps.max()), 3)
        summary["int8_on"] = ("BodyM Test-B pairs" if real
                              else "random inputs (no BodyM given: not a real check)")
        summary["int8_passes"] = bool(real) and (summary["int8_median_cm"] <= INT8_MEDIAN_LIMIT_CM
                                                 and summary["int8_worst_cm"] <= INT8_WORST_LIMIT_CM)
        names.append(q.name)
    seg_path, seg_name = export_segmenter(out, pretrained_segmenter)
    summary["segmenter_fp32_worst_prob"] = round(segmenter_gap(pretrained_segmenter, seg_path), 5)
    names.append(seg_path.name)
    if quantize:
        sq = out / "segmenter.int8.onnx"
        _quantize(seg_path, sq)
        names.append(sq.name)
    report = report if report is not None else _maybe_json(Path(ckpt).parent / "eval_report.json")
    ansur = ansur if ansur is not None else json.loads(
        (pkg_files("anthro") / "data" / "ansur_formulas.json").read_text())
    routing = routing if routing is not None else json.loads(
        (pkg_files("anthro") / "data" / "routing_default.json").read_text())
    conf = model_config(ck, report, ansur, routing, seg_name)
    (out / "model_config.json").write_text(json.dumps(conf, indent=1, default=_json_default) + "\n")
    names.append("model_config.json")
    summary["fp32_passes"] = summary["random_fp32_worst_cm"] <= FP32_LIMIT_CM and (
        not real or summary["bodym_fp32_worst_cm"] <= FP32_LIMIT_CM)
    manifest = write_manifest(out, names, conf["model_version"])
    summary["files"] = {n: round(v["bytes"] / 1e6, 1) for n, v in manifest["files"].items()}
    return summary


def _maybe_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None
