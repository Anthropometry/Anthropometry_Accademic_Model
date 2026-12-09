# anthro-device: measuring on the phone (S9)

Everything the Stitch Connect team needs to run the body-measurement model in the browser, offline.
Spec: [specs/s9-on-device/spec.md](../../specs/s9-on-device/spec.md) (approved 8 Dec 2026). Decisions D-050, D-055, D-056.

**Status (9 Dec 2026):** stage 2 done: `src/geometry.js` computes the 25 outline features, bit-identical
profiles and features within 1e-6 of Python (test/geometry.test.js).  `model_cases.json` (expected model outputs) needs Ryan's run of notebook 09 cell 4b.  stage 1 (photo steps) done and checked byte for byte against Python. Stage 2 (the 25
outline features) and stage 3 (`measure()`, formulas, output) are being built here; until then the app uses
the `server` backend behind the same `measure()` call.

## 1. Model files (from Ryan, not in Git)

From `MyDrive/anthro/device/`, put in Stitch Connect's `public/models/anthro/`:

| File | Size | Use |
| --- | --- | --- |
| `bodym_r4.fp16.onnx` | 22.4 MB | **the measurement model** (0.016 cm from the original on 50 test pairs) |
| `segmenter.fp16.onnx` | 22.1 MB | **the cutting-out tool** (mask overlap 0.998 with the full-size tool) |
| `model_config.json` | 48 KB | scalers, outline settings, formulas, routing, catalogue, expected errors, `bodym_side` |
| `MANIFEST.json` | 1 KB | sha256 of each file; `use` names the two files above; licence |

The smaller files in that folder (`*.int8.onnx`, `*.int8cal.onnx`) **failed** their checks (int8 model: 1.0 cm
median, 3.9 cm worst; int8 cutting-out tool: 0.81 mask overlap). Don't ship them; they can be used for speed
experiments only. The full-size `*.onnx` (≈43 MiB each) exceed Cloudflare's 25 MiB per-file limit.

## 2. Model inputs and outputs

**Cutting-out tool** `segmenter.fp16.onnx`

| | Name | Shape | Type | Meaning |
| --- | --- | --- | --- | --- |
| in | `image` | [1, 3, H, W] | float32 | RGB, **0–255** (not normalised: normalisation is inside the model); any H, W |
| out | `person` | [1, H, W] | float32 | probability of "person", 0–1 |

Resize the photo so its **short side is 1024 px** before running it (the Python reference segments at that size
too, D-054; smaller loses the gap between arm and waist). Python then scales the probability back to the
photo's own size; on the phone, run the photo steps on the 1024-px image instead (less memory). Stage 4
measures the effect against Python on real photos.

**Measurement model** `bodym_r4.fp16.onnx`

| | Name | Shape | Type | Meaning |
| --- | --- | --- | --- | --- |
| in | `x` | [1, 5, H, W] (r4: **256, 128**) | float32 | channels: front mask, side mask, height, weight, male |
| in | `g` | [1, 25] | float32 | the 25 outline features (standardised) |
| out | `z` | [1, 14] | float32 | the 14 BodyM measurements, standardised |

- Image size: **read it from `model_config.json` → `network.img_h`, `network.img_w`** (r4's checkpoint: 256 × 128).
  Every validated r4 number (Test-A/B scores, the expected errors, the export check) was computed at that size.
  An earlier version of this README said 512 × 256: that was wrong (it came from the training notes, which
  disagree with the checkpoint; being checked, see docs/CHALLENGES.md). Never hard-code the size.
- Channels 0–1: `cropPadResize(mask, img_h, img_w) / 255` (soft edges kept from the resize).
- Channels 2–3: `(height_cm − x_scaler.mean[0]) / x_scaler.std[0]`, same for weight with index 1, each filled over
  the whole image plane. Channel 4: 1 for male, 0 for female, filled the same way.
- No weight given: use the typical weight for the height and sex (`typical_weight` in the config) and flag
  `weight_assumed`.
- Output in cm: `cm[i] = z[i] × y_scaler.std[i] + y_scaler.mean[i]`, in the order of `network.output`.
- The 25 features, in this order (`g`): `chest_W chest_D chest_C0 chest_C_hat chest_DW chest_side_split
  chest_merge waist_W waist_D waist_C0 waist_C_hat waist_DW waist_side_split waist_merge hip_W hip_D hip_C0
  hip_C_hat hip_DW hip_side_split hip_merge fullness edge_soft mask_px_height geo_ok`, measured on the full
  960 × 720 canvases, corrected and standardised with `geo_fit` (`(value − mean) / std`, missing → 0, clipped
  to ±6). Python: `src/anthro/geometry.py`, `src/anthro/geometry_fit.py` (`measure_pair`, `level_table`,
  `apply_correction`, `feature_matrix`). JavaScript: `src/geometry.js` → `measurePair`, `levelTable`,
  `featureVector`, `featuresInRange`.

## 3. Which way the side photo faces

The side silhouette must face the same way as BodyM's. `model_config.json` → **`bodym_side`** says which way
BodyM's side outlines face (`"left"` or `"right"`), read from the BodyM masks by `anthro side-direction`. The
code reads the person's direction from the feet (toes point forward) and **mirrors the side canvas when it
differs** (`photo.js` → `silhouette`, `facing`). So the person may turn either way; the capture screen should
still ask for one direction so the feet are clear. If the feet can't be read, the photo is used as taken
with a note.

## 4. Preparation code (stage 1, done)

`src/photo.js`, `src/resample.js`, no dependencies:

| Function | Python original | What |
| --- | --- | --- |
| `clean(prob, h, w)` | `photo.clean` | largest person, small holes filled, people counted, soft edges near the body |
| `check(body, h, w, people, view, tilt)` | `photo.check` | refusals, **same wording** as Python |
| `facing(body, h, w)` | `photo.facing` | side direction from the feet |
| `toBodym(soft, body, h, w)` | `photo.to_bodym` | head to heel, 832 px tall, 960 × 720, pure 0/255 |
| `silhouette(prob, h, w, view, bodymSide, tilt)` | `photo.silhouette` | all of the above; throws `PhotoError` |
| `cropPadResize(mask, h, w, imgH, imgW)` | `preprocess.crop_pad_resize` | the network's image channels |
| `resizeBilinear(...)` | Pillow `resize(BILINEAR)` | exact port (fixed point, horizontal then vertical) |

## 5. Test images with expected results

`test/golden/` (drawn people, no real photos; regenerate with `python scripts/make_golden_s9.py`):

- `cases.json` + `*.f32.gz`: 10 person-probability maps (1400 × 1000, float32, gzip) with the expected result:
  the canvas sha256 and body pixel count, facing, mirrored, and both network images (`crop_512x256_sha256`,
  `crop_256x128_sha256`), or the exact refusal text. Cases: front, front with a hole, side facing right, side
  facing left, side with the arm forward (refused), two people (refused), feet cut off (refused), body too
  small (refused), phone tilted (refused), empty (refused).
- `geometry_cases.json`: for 3 drawn front/side pairs × 2 people, the width/depth profiles (checksums), the
  level table and `g` under a made-up fit (TEST_FIT in the script; r4's fit is in `model_config.json`).
- `model_cases.json` (from notebook 09, cell 4b, real r4 model): for 3 front/side pairs, the 25 features `g`,
  the number channels, `z` and the 14 values in cm from PyTorch and from `bodym_r4.fp16.onnx`.

Run: `node --test` in this folder (Node 22). With the real config, `ANTHRO_MODEL_CONFIG=path/to/model_config.json
node --test` also checks `g` against `model_cases.json` (skipped otherwise).

## 6. Licence

The model is trained on BodyM (CC BY-NC 4.0): **non-commercial use only**, with attribution in the About
screen. Model files are never committed to Git.
