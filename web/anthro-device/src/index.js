/**
 * `createMeasure(backend)` gives the spec's `measure(front, side, person, tilt?)`: two photos and a person's details in, the `anthro-output/1` document out,
 * either on the phone (`device` backend: ONNX Runtime Web, nothing leaves the phone) or through the web API
 * (`server` backend: POST /v1/measure, S7c). Both give the same document shape and refuse the same way:
 * a `Refused` error with a list of reasons that can each be shown on their own.
 *
 * Why the pieces are injected (`ort`, `fetch`, `decodeImage`): the app owns its copy of onnxruntime-web and
 * its network layer, and the tests run in Node without a browser or model files.
 *
 * Why the photo steps run at the segmenter's size (short side 1024 px) and not the photo's full size: the
 * server scales the probability back to the full photo (12 MP on most phones) before cleaning it; on a phone
 * that is ~50 MB of float32 per photo and seconds of work for an outline that is then shrunk to 832 px tall
 * anyway (README §2, S9 spec). Stage 4 measures the difference on real photos.
 *
 * Challenges: model files are 22 MB each, so they are fetched once and checked against MANIFEST.json
 * (sha256) before use: a half-downloaded or swapped file is refused rather than giving wrong numbers.
 */
import { silhouette, PhotoError, CANVAS } from './photo.js';
import { predictFromCanvases, PredictError } from './predict.js';

export { PhotoError } from './photo.js';
export { PredictError } from './predict.js';

export const SEG_SHORT_SIDE = 1024;
export const MAX_PHOTO_PIXELS = 40_000_000;
export const MIN_PHOTO_PIXELS = 300_000;

/** A refusal: `reasons` are the sentences to show, as the server's 422 {error: 'refused', reasons}. */
export class Refused extends Error {
  constructor(reasons) {
    super(reasons.join('; '));
    this.reasons = reasons;
  }
}

/** serve._reasons: 'front photo: a; b' -> ['front photo: a', 'front photo: b']. */
export function splitReasons(message) {
  const i = message.indexOf(': ');
  if (i >= 0 && message.slice(0, i).endsWith('photo')) {
    const head = message.slice(0, i);
    return message.slice(i + 2).split('; ').map((r) => `${head}: ${r}`);
  }
  return [message];
}

export async function sha256Hex(buffer) {
  const d = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/**
 * Fetch MANIFEST.json, model_config.json and the two models named in the manifest's `use`; check every
 * file's sha256; open both models. `baseUrl` ends with '/'.
 */
export async function loadPackage({ baseUrl, ort, fetch = globalThis.fetch, sessionOptions = {} }) {
  const get = async (name) => {
    const r = await fetch(new URL(name, baseUrl));
    if (!r.ok) throw new Error(`${name}: download failed (HTTP ${r.status})`);
    return r.arrayBuffer();
  };
  const manifest = JSON.parse(new TextDecoder().decode(await get('MANIFEST.json')));
  const use = manifest.use || {};
  if (!use.model || !use.segmenter) throw new Error('MANIFEST.json does not name the model and segmenter to use');
  const files = {};
  for (const name of [use.model, use.segmenter, 'model_config.json']) {
    const want = manifest.files?.[name]?.sha256;
    if (!want) throw new Error(`${name} is not listed in MANIFEST.json`);
    const buf = await get(name);
    if ((await sha256Hex(buf)) !== want) throw new Error(`${name} does not match MANIFEST.json: download it again`);
    files[name] = buf;
  }
  const config = JSON.parse(new TextDecoder().decode(files['model_config.json']));
  const model = await ort.InferenceSession.create(new Uint8Array(files[use.model]), sessionOptions);
  const segmenter = await ort.InferenceSession.create(new Uint8Array(files[use.segmenter]), sessionOptions);
  return { manifest, config, ...sessionsFor(ort, model, segmenter) };
}

/** runModel / runSegmenter over two open sessions (also used by tests with fake sessions). */
export function sessionsFor(ort, model, segmenter) {
  const runModel = async (x, xDims, g) => {
    const feeds = { x: new ort.Tensor('float32', x, xDims) };
    if (model.inputNames.includes('g')) feeds.g = new ort.Tensor('float32', g, [1, g.length]);
    return (await model.run(feeds)).z.data;
  };
  const runSegmenter = async (chw, h, w) => (await segmenter.run({ image: new ort.Tensor('float32', chw, [1, 3, h, w]) })).person.data;
  return { runModel, runSegmenter };
}

/**
 * Browser decoder: the photo turned upright (EXIF) and scaled so its short side is `shortSide`.
 * @returns {Promise<{rgba: Uint8ClampedArray, h: number, w: number, fullH: number, fullW: number}>}
 */
export async function decodeImageBrowser(blob, shortSide = SEG_SHORT_SIDE) {
  const bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const fullW = bmp.width, fullH = bmp.height;
  const k = shortSide / Math.min(fullW, fullH);
  const w = Math.round(fullW * k), h = Math.round(fullH * k);
  const cv = new OffscreenCanvas(w, h);
  const ctx = cv.getContext('2d');
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bmp, 0, 0, w, h);
  bmp.close();
  return { rgba: ctx.getImageData(0, 0, w, h).data, h, w, fullH, fullW };
}

/** RGBA (H x W x 4) -> float32 [3, H, W] in 0-255, the segmenter's input. */
export function toCHW(rgba, h, w) {
  const n = h * w, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = rgba[4 * i];
    out[n + i] = rgba[4 * i + 1];
    out[2 * n + i] = rgba[4 * i + 2];
  }
  return out;
}

function checkSize(fullW, fullH) {
  const n = fullW * fullH;
  if (n > MAX_PHOTO_PIXELS) throw new PhotoError(`photo too large (${fullW}x${fullH})`);
  if (n < MIN_PHOTO_PIXELS) throw new PhotoError(`photo too small (${fullW}x${fullH}): use the phone camera's normal size`);
}

const tiltOf = (t) => (t && t.pitch !== null && t.pitch !== undefined ? { pitch: t.pitch, roll: t.roll ?? 0 } : null);

/**
 * On the phone.
 * @param {object} pkg from loadPackage (config, runModel, runSegmenter)
 * @param {Blob} front, side  the photos
 * @param {object} person {sex, heightCm, weightKg?, ageRange?, heightKind?, weightKind?, clothing?}
 * @param {object} [tilt] {front: {pitch, roll}, side: {pitch, roll}} from the phone's motion sensor
 * @param {object} [opts] {decodeImage, now}
 */
export async function measureOnDevice(pkg, front, side, person, tilt = {}, opts = {}) {
  const decode = opts.decodeImage || decodeImageBrowser;
  const { config } = pkg;
  try {
    const sil = {};
    for (const view of ['front', 'side']) {
      const blob = view === 'front' ? front : side;
      const im = await decode(blob, SEG_SHORT_SIDE);
      checkSize(im.fullW, im.fullH);
      const prob = await pkg.runSegmenter(toCHW(im.rgba, im.h, im.w), im.h, im.w);
      sil[view] = silhouette(prob, im.h, im.w, view, view === 'side' ? config.bodym_side : null,
        tiltOf(tilt?.[view]));
    }
    const doc = await predictFromCanvases(config, sil.front.mask, sil.side.mask, person, pkg.runModel, opts.now);
    doc.inputs = { kind: 'photos', segmenter: config.segmenter?.name ?? null,
      segmenter_version: `onnx, ${config.model_version}`, side_facing: sil.side.facing,
      side_mirrored: sil.side.mirrored };
    doc.warnings.push(...sil.front.notes, ...sil.side.notes);
    return doc;
  } catch (e) {
    if (e instanceof PhotoError || e instanceof PredictError) throw new Refused(splitReasons(e.message));
    throw e;
  }
}

/** Through the web API (S7c). The API key is the app's to keep: never put it in this repository. */
export async function measureOnServer({ url, apiKey, fetch = globalThis.fetch }, front, side, person, tilt = {}) {
  const form = new FormData();
  form.append('front', front, 'front.jpg');
  form.append('side', side, 'side.jpg');
  const fields = { height_cm: person.heightCm, sex: person.sex, height_kind: person.heightKind,
    age_range: person.ageRange, weight_kg: person.weightKg, weight_kind: person.weightKind,
    clothing: person.clothing, front_pitch: tilt?.front?.pitch, front_roll: tilt?.front?.roll,
    side_pitch: tilt?.side?.pitch, side_roll: tilt?.side?.roll };
  for (const [k, v] of Object.entries(fields)) if (v !== null && v !== undefined) form.append(k, String(v));
  const r = await fetch(new URL('v1/measure', url), { method: 'POST', body: form, headers: { 'X-API-Key': apiKey } });
  const body = await r.json().catch(() => null);
  if (r.status === 422 && body?.error === 'refused') throw new Refused(body.reasons);
  if (!r.ok) throw new Error(`server answered ${r.status}: ${body?.detail ?? 'no detail'}`);
  return body;
}

/**
 * The spec's interface: `const measure = createMeasure(backend)`, then `measure(front, side, person, tilt?)`.
 * `backend` is {kind: 'device', pkg, decodeImage?} or {kind: 'server', url, apiKey, fetch?}; switching is a
 * setting and the app never knows which one answered.
 */
export function createMeasure(backend) {
  if (backend.kind === 'device') {
    return (front, side, person, tilt) => measureOnDevice(backend.pkg, front, side, person, tilt,
      { decodeImage: backend.decodeImage, now: backend.now });
  }
  if (backend.kind === 'server') return (front, side, person, tilt) => measureOnServer(backend, front, side, person, tilt);
  throw new Error(`unknown backend '${backend.kind}'`);
}

export { CANVAS };
