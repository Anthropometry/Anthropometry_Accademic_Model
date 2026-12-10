"""S9 golden cases: drawn people run through the Python photo steps, saved for the JavaScript tests.

No real people or photos: every input is drawn here from ellipses and bars, blurred into soft probabilities.
The JavaScript port must reproduce each output exactly (sha256 of the canvas bytes) or refuse with the same
words. Run from the repository root:  python scripts/make_golden_s9.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from anthro import photo
from anthro.preprocess import crop_pad_resize

OUT = Path("web/anthro-device/test/golden")
H, W = 1400, 1000


def person(h=H, w=W, cx=500, top=150, height=1100, arms="out", feet="right", hole=False, scale=1.0):
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), bool)
    s = height / 1100 * scale
    head_cy, head_r = top + 70 * s, 70 * s
    m |= (xx - cx) ** 2 + (yy - head_cy) ** 2 <= head_r ** 2
    m |= (abs(xx - cx) <= 30 * s) & (yy >= top + 130 * s) & (yy <= top + 170 * s)            # neck
    m |= (abs(xx - cx) <= 150 * s) & (yy >= top + 170 * s) & (yy <= top + 600 * s)           # torso
    leg_top, leg_bot = top + 600 * s, top + height * s - 30 * s
    for side in (-1, 1):
        lx = cx + side * 70 * s
        m |= (abs(xx - lx) <= 55 * s) & (yy >= leg_top) & (yy <= leg_bot)                 # legs
        fx = lx + (60 * s if feet == "right" else -60 * s)
        m |= (abs(xx - fx) <= 75 * s) & (yy > leg_bot) & (yy <= top + height * s)            # feet
        if arms == "out":       # A-pose: a bar from the shoulder outwards and down, clear of the torso
            for t in np.linspace(0, 1, 400):
                ax, ay = cx + side * (165 * s + 250 * s * t), top + 190 * s + 380 * s * t
                m |= (xx - ax) ** 2 + (yy - ay) ** 2 <= (28 * s) ** 2
        elif arms == "forward":  # side view with the arm held forward: a separate run in the upper torso
            m |= (abs(xx - (cx + 300 * s)) <= 30 * s) & (yy >= top + 300 * s) & (yy <= top + 700 * s)
            m |= (xx >= cx) & (xx <= cx + 330 * s) & (yy >= top + 200 * s) & (yy <= top + 320 * s)  # shoulder
    if hole:
        m &= ~((xx - cx) ** 2 + (yy - (top + 400 * s)) ** 2 <= 12 ** 2)
    return m


def soft(m: np.ndarray) -> np.ndarray:
    p = ndimage.gaussian_filter(m.astype(np.float32), 1.5)
    return np.clip(p, 0, 1).astype(np.float32)


def save(name: str, arr: np.ndarray) -> str:
    fn = f"{name}.f32.gz"
    (OUT / fn).write_bytes(gzip.compress(np.ascontiguousarray(arr, np.float32).tobytes(), 9, mtime=0))
    return fn


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, np.uint8).tobytes()).hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    two = person(cx=270, arms="none") | person(cx=760, arms="none", top=200, height=1000)
    cases = [
        ("front_ok", person(), "front", None, None),
        ("front_hole", person(hole=True), "front", None, None),
        ("side_right", person(arms="none", feet="right"), "side", "left", None),
        ("side_left", person(arms="none", feet="left"), "side", "left", None),
        ("side_arm_forward", person(arms="forward"), "side", "left", None),
        ("two_people", two, "front", None, None),
        ("feet_cut", person(top=330), "front", None, None),
        ("too_small", person(top=300, height=500), "front", None, None),
        ("tilted", person(), "front", None, (7.5, 2.5)),
        ("empty", np.zeros((H, W), bool), "front", None, None),
    ]
    out = []
    for name, m, view, bodym_side, tilt in cases:
        p = soft(m)
        case = {"name": name, "h": H, "w": W, "view": view, "bodym_side": bodym_side,
                "tilt": None if tilt is None else {"pitch": tilt[0], "roll": tilt[1]},
                "prob": save(name, p)}
        case.update(expected(p, view, bodym_side, tilt))
        out.append(case)
    (OUT / "cases.json").write_text(json.dumps(out, indent=1) + "\n")
    geo_out = geometry_cases()
    (OUT / "geometry_cases.json").write_text(json.dumps(geo_out, indent=1) + "\n")
    print(f"{len(out)} photo cases and {len(geo_out)} outline-feature cases written to {OUT}")


def expected(p, view, bodym_side, tilt) -> dict:
    """Python photo steps on one probability map: canvas and network images, or the refusal."""
    try:
        s = _silhouette(p, view, bodym_side, tilt)
    except photo.PhotoError as e:
        return {"error": str(e)}
    return {"error": None, "mask_sha256": sha(s.mask), "facing": s.facing, "mirrored": s.mirrored,
            "notes": s.notes, "mask_sum": int((s.mask > 0).sum()),
            "crop_512x256_sha256": sha(crop_pad_resize(s.mask > 127, 512, 256)),
            "crop_256x128_sha256": sha(crop_pad_resize(s.mask > 127, 256, 128))}


def _silhouette(p, view, bodym_side, tilt):
    return photo.silhouette(np.zeros((1, 1, 3), np.uint8), lambda _rgb: p, view, bodym_side, tilt)




# ------------------------------------------------------------- stage 2: outline features (no model needed)

GEO_PAIRS = [("front_ok", "side_right"), ("front_ok", "side_left"), ("front_hole", "side_left")]
# A made-up fit (NOT r4's): exercises correction, standardising and clipping with known numbers. The real fit
# lives in model_config.json (from the checkpoint, never committed); model_cases.json checks it end to end.
TEST_FIT = {
    "params": None,
    "correction": {lv: {"intercept": 0.9 + 0.01 * i, "coef": [0.05, 0.002, -0.01, 0.03, 0.04]}
                   for i, lv in enumerate(("chest", "waist", "hip"))},
    "scaler": {"mean": [40.0, 30.0, 120.0, 125.0, 0.75, 0.5, 0.3] * 3 + [1.0, 0.01, 830.0, 0.9],
               "std": [5.0, 4.0, 15.0, 15.0, 0.1, 0.05, 0.4] * 3 + [0.3, 0.02, 10.0, 0.3]},
}


def sha_f32(a) -> str:
    return hashlib.sha256(np.asarray(a, np.float32).tobytes()).hexdigest()


def _plain(v):
    v = float(v)
    return None if np.isnan(v) else v


def geometry_cases() -> list[dict]:
    """Outline features of drawn pairs: the level table (before standardising) and `g` under TEST_FIT."""
    import tempfile

    import pandas as pd
    from PIL import Image

    from anthro import geometry as geo
    from anthro import geometry_fit as gfit
    from anthro.config import HEIGHT_COL, SEX_COL, SUBJECT_COL, WEIGHT_COL
    cases = {c["name"]: c for c in json.loads((OUT / "cases.json").read_text())}
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        for f, s in GEO_PAIRS:
            masks = []
            for name in (f, s):
                c = cases[name]
                p = np.frombuffer(gzip.decompress((OUT / c["prob"]).read_bytes()), np.float32)
                masks.append(_silhouette(p.reshape(c["h"], c["w"]), c["view"], c["bodym_side"], None).mask)
            fp, sp = Path(tmp) / "f.png", Path(tmp) / "s.png"
            Image.fromarray(masks[0]).save(fp)
            Image.fromarray(masks[1]).save(sp)
            for person in ({"height_cm": 170.0, "weight_kg": 65.0, "sex": "female"},
                           {"height_cm": 182.5, "weight_kg": 88.0, "sex": "male"}):
                try:
                    m = gfit.measure_pair(fp, sp, person["height_cm"])
                except geo.GeometryError:
                    m = None
                df = pd.DataFrame({HEIGHT_COL: [person["height_cm"]], WEIGHT_COL: [person["weight_kg"]],
                                   SEX_COL: [person["sex"]], SUBJECT_COL: ["p"]})
                t = gfit.level_table(df, gfit.single_cache(m), None)
                tc = gfit.apply_correction(t, TEST_FIT)
                out.append({"front": f, "side": s, "person": person,
                            "profile": None if m is None else {
                                "mask_px_height": float(m["mask_px_height"]),
                                "sil_volume_l": float(m["sil_volume_l"]),
                                "edge_soft": float(m["edge_soft"]),
                                "w_cm_sha256": sha_f32(m["w_cm"]),
                                "d_cm_sha256": sha_f32(m["d_cm"]),
                                "n_runs": [int(v) for v in m["n_runs"]]},
                            "table": {k: _plain(tc[k].iloc[0]) for k in gfit.feature_names()},
                            "g_test_fit": [float(v) for v in gfit.feature_matrix(t, TEST_FIT)[0]],
                            "in_range_test_fit": gfit.features_in_range(t, TEST_FIT)})
    return out


# ------------------------------------------------------------------ stage 2/3 cases (needs the real r4 model)

PERSON = {"height_cm": 170.0, "weight_kg": 65.0, "sex": "female"}


def model_cases(ckpt, onnx_path=None, out_file=None) -> list[dict]:
    """For every accepted drawn case: the 25 outline features, the 3 number channels, the network output
    (standardised and in cm) from PyTorch and, if given, from the ONNX file. Run in Colab (notebook 09) where
    the trained model lives; the result is numbers only and may be committed."""
    import tempfile

    import torch
    from PIL import Image

    from anthro import checkpoint
    from anthro.model import forward
    from anthro.predict import model_inputs
    net, cfg, xs, ys, ck = checkpoint.load(ckpt, "cpu")
    sess = None
    if onnx_path:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    cases = json.loads((OUT / "cases.json").read_text())
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        masks = {}
        for c in cases:
            if c["error"]:
                continue
            raw = gzip.decompress((OUT / c["prob"]).read_bytes())
            p = np.frombuffer(raw, np.float32).reshape(c["h"], c["w"])
            masks[c["name"]] = _silhouette(p, c["view"], c["bodym_side"], None).mask
        pairs = [("front_ok", "side_right"), ("front_ok", "side_left"), ("front_hole", "side_left")]
        for f, s in pairs:
            fp, sp = Path(tmp) / "f.png", Path(tmp) / "s.png"
            Image.fromarray(masks[f]).save(fp)
            Image.fromarray(masks[s]).save(sp)
            x, g, reasons, _ = model_inputs(cfg, xs, ck, fp, sp, PERSON)
            with torch.no_grad():
                z = forward(net, x, g).numpy()
            img = x[0, :2].numpy().astype(np.float32).tobytes()
            row = {"front": f, "side": s, "person": PERSON, "reasons": reasons,
                   "img_h": cfg.img_h, "img_w": cfg.img_w,
                   "x_image_sha256": hashlib.sha256(img).hexdigest(),
                   "x_numbers": [float(v) for v in x[0, 2:, 0, 0].numpy()],
                   "g": [float(v) for v in g[0].numpy()],
                   "z_torch": [float(v) for v in z[0]],
                   "cm_torch": [round(float(v), 4) for v in ys.decode(z)[0]]}
            if sess is not None:
                feeds = {"x": x.numpy().astype(np.float32)}
                if "g" in {i.name for i in sess.get_inputs()}:
                    feeds["g"] = g.numpy().astype(np.float32)
                zo = sess.run(["z"], feeds)[0]
                row["cm_onnx"] = [round(float(v), 4) for v in ys.decode(zo)[0]]
            out.append(row)
    if out_file:
        Path(out_file).write_text(json.dumps({"model": str(Path(ckpt).name), "cases": out}, indent=1) + "\n")
    return out


# ---------------------------------------------- stage 3: from the network output to the document (fake model)

F, M = "female", "male"
PREDICT_PEOPLE = [
    ("front_ok", "side_right", {"sex": F, "height_cm": 170.0, "weight_kg": 65.0, "age_range": "25-34"}),
    ("front_ok", "side_right", {"sex": M, "height_cm": 182.5, "weight_kg": None, "height_kind": "stated"}),
    ("front_ok", "side_left", {"sex": F, "height_cm": 158.0, "weight_kg": 110.0, "clothing": "tight"}),
    ("front_ok", "side_left", {"sex": M, "height_cm": 199.0, "weight_kg": 190.0}),
    ("front_hole", "side_left", {"sex": F, "height_cm": 170.0, "weight_kg": 65.0}),
    ("front_ok", "side_right", {"sex": F, "height_cm": 170.0, "weight_kg": 65.0, "age_range": "13-14"}),
    ("front_ok", "side_right", {"sex": F, "height_cm": 250.0, "weight_kg": 10.0}),
    ("front_ok", "side_right", {"sex": "other", "height_cm": 170.0, "weight_kg": 65.0}),
    ("front_ok", "side_right", {"sex": F, "height_cm": 170.0, "weight_kg": 65.0, "age_range": "adult"}),
]


def predict_cases(out_file) -> dict:
    """A small model trained on fake data (tests/conftest.make_hybrid_run): its model_config.json, the network
    output for each case and the document Python's `predict` makes. The phone code, given the same output,
    must make the same document. Fake data and fake weights only: safe to commit (D-014)."""
    import sys
    import tempfile

    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from conftest import make_hybrid_run

    from anthro import export_onnx, predict, suppliers
    from anthro.model import forward
    cases = {c["name"]: c for c in json.loads((OUT / "cases.json").read_text())}
    out = []
    with tempfile.TemporaryDirectory() as tmp:
        run = make_hybrid_run(Path(tmp) / "run")
        net, cfg, xs, ys, ck = checkpoint_load(run["ckpt"])
        tw = predict._tw_fit(ck, run["data"])
        ck.setdefault("extra", {})["typical_weight"] = tw
        report = predict.load_report(run["ckpt"], None)
        config = export_onnx.model_config(ck, report, predict.load_ansur(None), suppliers.load_routing(None),
                                          "test")
        for f, s, who in PREDICT_PEOPLE:
            paths = []
            for name in (f, s):
                c = cases[name]
                p = np.frombuffer(gzip.decompress((OUT / c["prob"]).read_bytes()), np.float32)
                path = Path(tmp) / f"{name}.png"
                Image.fromarray(_silhouette(p.reshape(c["h"], c["w"]), c["view"], c["bodym_side"], None).mask
                                ).save(path)
                paths.append(path)
            kw = {"weight_kg": who.get("weight_kg"), "age_range": who.get("age_range"),
                  "height_kind": who.get("height_kind", "measured"), "clothing": who.get("clothing")}
            row = {"front": f, "side": s, "person": who, "z": None, "doc": None, "error": None}
            try:
                person, _ = predict._person(who["sex"], kw["age_range"], who["height_cm"], kw["weight_kg"],
                                            kw["height_kind"], kw["clothing"], tw)
                x, g, _, _ = predict.model_inputs(cfg, xs, ck, paths[0], paths[1], person)
                with torch.no_grad():
                    row["z"] = [float(v) for v in forward(net, x, g).numpy()[0]]
                doc = predict.predict(paths[0], paths[1], who["height_cm"], who["sex"], run["ckpt"],
                                      data_root=run["data"], **kw)
                row["doc"] = {k: v for k, v in doc.items() if k not in ("created_at", "model_version")}
            except predict.PredictError as e:
                row["error"] = str(e)
            out.append(row)
    doc = {"config": config, "cases": out}
    Path(out_file).write_text(json.dumps(export_onnx.strict_json(doc), indent=1, allow_nan=False) + "\n")
    return doc


def checkpoint_load(ckpt):
    from anthro import checkpoint
    return checkpoint.load(ckpt, "cpu")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="trained model: also write the stage 2/3 cases")
    ap.add_argument("--onnx", help="the ONNX file to check as well (e.g. bodym_r4.fp16.onnx)")
    ap.add_argument("--out", default=str(OUT / "model_cases.json"))
    ap.add_argument("--stage3", action="store_true", help="write predict_cases.json (fake model, CPU)")
    a = ap.parse_args()
    if a.stage3:
        print(len(predict_cases(OUT / "predict_cases.json")["cases"]), "predict cases written")
    elif a.ckpt:
        print(len(model_cases(a.ckpt, a.onnx, a.out)), "model cases written to", a.out)
    else:
        main()
