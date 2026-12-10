# S9: the model on the phone, inside Stitch Connect (offline)

**Status:** approved by Ryan, 8 Dec 2026 ("i approve the S9 spec"; D-050, D-055, D-056).
**Branch:** `s9-on-device`

## Goal (one sentence)

Run the whole chain (two photos + height → `anthro-output/1`) inside Stitch Connect on the phone, with no photo
leaving the device, while the app can already test end to end today through the S7c server.

## Two backends, one interface (end-to-end now, offline later)

The app calls one function and never knows which backend answered:

```ts
measure(front: Blob, side: Blob, person: {heightCm, sex, weightKg?, ageRange?, weightKind?},
        tilt?: {front?: {pitch, roll}, side?: {pitch, roll}}) → Promise<AnthroOutput>   // anthro-output/1
```

| Backend | Available | How | Use |
| --- | --- | --- | --- |
| `server` | **now** | POST to the S7c API (`/v1/measure`), laptop + Cloudflare tunnel (docs/DEPLOY.md §2) | end-to-end testing while S9 is built |
| `device` | when S9 passes its acceptance criteria | this spec | the demo and later releases |

Same input, same output schema, same refusal reasons, so switching is a setting. The `server` backend sends
photos over the internet: test volunteers must be told (consent text), and it is for testing only.

## What runs on the phone

| Step | Today in Python | On the phone |
| --- | --- | --- |
| 1. Photo checks (one person, whole body, tilt) | `photo.check`, `photo.clean` | JavaScript port |
| 2. Cut out the body | DeepLabV3-ResNet101 (230 MB) | **DeepLabV3-MobileNetV3** (ONNX, int8 ~11 MB; D-055), crop-then-segment, edge refinement |
| 3. BodyM canvas (crop head to heel, 832 px body on 960 × 720, mirror side, pure 0/255) | `photo.to_bodym` | JavaScript port, **pixel-identical** |
| 4. 25 outline measurements | `geometry`, `geometry_fit` | JavaScript port |
| 5. Network (5 channels, **256 × 128** for r4, + 25 features) | `best.pt` (r4, 44.8 MB) | `bodym_r4.fp16.onnx` (22.4 MB; int8 failed its checks, D-056) |
| 6. ANSUR formulas (incl. Black-fitted), routing, range and order checks, output | `predict`, `ansur`, `output` | JavaScript port reading `model_config.json` |

Runtime: **ONNX Runtime Web** (WebAssembly; WebGPU where present) (D-055). First load about 30–35 MB, cached by
the PWA's service worker; offline after that.

## Files delivered to the Stitch Connect team

| File | Goes in Stitch Connect | Built by |
| --- | --- | --- |
| `bodym_r4.onnx` | `public/models/anthro/` (static, same origin, cached by the service worker) | `anthro export-onnx` (this step) |
| `segmenter.onnx` | `public/models/anthro/` | `anthro export-onnx --segmenter` |
| `model_config.json` (geo_fit, scaling statistics, ANSUR formulas, routing, catalogue, expected errors, model version) | `public/models/anthro/` | `anthro export-onnx` |
| `MANIFEST.json` (sha256 of each file, licence CC BY-NC 4.0, model version) | `public/models/anthro/` | `anthro export-onnx` |
| `anthro-device` JavaScript module (`measure()` with both backends) | `src/lib/anthro/` (copied from this repo's `web/anthro-device/`) | this step |
| `anthro-output-1.schema.json`, `measurements.json` | `src/lib/anthro/` | already in `src/anthro/data/` |

Model files are **never committed** to either repository (D-014): they are built in Colab from `best.pt` and
handed over through Drive. Anyone using the app can still copy them from the browser: non-commercial only.

## Method and why

- **ONNX export from PyTorch** (`torch.onnx.export`), then int8 dynamic quantisation. Rejected: TensorFlow.js
  (second conversion, no gain), MediaPipe for the network (cannot run our model).
- **MobileNetV3 for cutting out**: same family and labels as tool A; MediaPipe pose kept only to find the person
  for the crop. Rejected: MediaPipe selfie masks (soft, blobby edges: exactly what broke D-054).
- **Golden tests**: Python writes test cases (BodyM masks and synthetic photos, no real people) with expected
  canvases, features and results; the JavaScript must reproduce them. A one-pixel scaling difference shifts
  every measurement, so the canvas must match exactly.
- **No predictions shown to collectors before the tape values are saved** (collection app only; avoids bias).

## Acceptance criteria (testable)

- [ ] `anthro export-onnx` writes the four files; ONNX fp32 matches PyTorch within 0.05 cm on 100 Test-B
      pairs; int8 within 0.3 cm median, 1.0 cm worst (else ship fp32, ~45 MB).
- [ ] JavaScript `to_bodym` is pixel-identical to Python on all golden cases; the 25 features within 1e-4
      relative; final measurements within 0.1 cm.
- [ ] Phone cutting-out vs tool A on the pilot people: mask overlap (IoU) ≥ 0.95, head-to-heel height within
      1%, model results within 1 cm median per measurement; and both compared with the tape.
- [ ] Refusals and retake reasons identical in wording to the Python output for the same input.
- [ ] `device` backend makes **no network request** after the files are cached (test intercepts fetch).
- [ ] Time per measurement on a mid-range Android phone (Ryan's test phone) reported; target ≤ 10 s.
- [ ] `server` backend works against the S7c API with the same inputs and outputs.

## How it is scored

Per person, against the Python pipeline (same masks → same numbers) and against the tape on the pilot people.

## Security, licence and privacy checks

- Data never committed: no photos, masks, checkpoints or ONNX files; golden cases use BodyM masks only from the
  local data folder, generated at test time.
- Safe loading: ONNX files checked against `MANIFEST.json` sha256 before use.
- Inputs validated: same checks as Python (size, type, height range, age range).
- Licence: BodyM-derived weights, CC BY-NC 4.0 attribution shown in the app's About screen.

## Accessibility and fairness checks

- Results by sex and body-size band on the pilot people; the hip shortfall for wide-hipped women is reported,
  not hidden.
- Phones that cannot run it (too little memory, old browser) get the `server` backend or a clear message.

## Tests to write

| Test | Allow or refuse |
| --- | --- |
| ONNX vs PyTorch on Test-B pairs | allow within limits |
| int8 beyond limits | refuse int8, keep fp32 |
| Golden canvas pixel-identical | allow / fail on any pixel |
| Manifest checksum mismatch | refuse to load |
| Two people, feet cut off, arms touching waist | refuse with the Python wording |
| Offline after first load | no fetch |

## Open questions for Ryan

1. Test phone model (for the timing target)?
2. ~~Where Stitch Connect is hosted~~ Cloudflare (Ryan, 8 Dec 2026). Cloudflare limits each static file to 25 MiB:
   the fp16 files (~21.4 MiB each) fit; the float32 files (~43 MiB) do not.
3. JavaScript tests use Node's built-in test runner (no new dependency). Agreed?
