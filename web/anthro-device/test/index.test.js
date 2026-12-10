// S9 stage 3: measure() on the phone (fake ONNX Runtime, golden probability maps) and through the server
// (fake fetch). The device document must equal Python's for the same network output.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { loadPackage, createMeasure, Refused, splitReasons, toCHW } from '../src/index.js';

const dir = new URL('./golden/', import.meta.url);
const photoCases = Object.fromEntries(JSON.parse(readFileSync(new URL('cases.json', dir))).map((c) => [c.name, c]));
const { config, cases } = JSON.parse(readFileSync(new URL('predict_cases.json', dir)));
const prob = (name) => {
  const b = gunzipSync(readFileSync(new URL(photoCases[name].prob, dir)));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

// fake ONNX Runtime: the "segmenter" returns the drawn map named in the photo, the "model" returns case z
class Tensor { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } }
function fakeOrt(z, log) {
  return {
    Tensor,
    InferenceSession: {
      create: async (bytes) => {
        const kind = new TextDecoder().decode(bytes);
        if (kind === 'model') {
          return { inputNames: ['x', 'g'], run: async (f) => { log.push(['model', f.x.dims, f.g.dims]); return { z: { data: Float32Array.from(z) } }; } };
        }
        return { inputNames: ['image'], run: async (f) => { log.push(['seg', f.image.dims]); return { person: { data: prob(log.photo.shift()) } }; } };
      },
    },
  };
}
const enc = (s) => new TextEncoder().encode(s).buffer;
const sha = (b) => createHash('sha256').update(Buffer.from(b)).digest('hex');
function site(overrides = {}) {
  const files = { 'bodym_r4.fp16.onnx': enc('model'), 'segmenter.fp16.onnx': enc('segmenter'),
    'model_config.json': enc(JSON.stringify(config)) };
  const manifest = { use: { model: 'bodym_r4.fp16.onnx', segmenter: 'segmenter.fp16.onnx' },
    files: Object.fromEntries(Object.entries(files).map(([n, b]) => [n, { sha256: sha(b) }])) };
  Object.assign(files, overrides, { 'MANIFEST.json': enc(JSON.stringify(manifest)) });
  return async (url) => {
    const name = String(url).split('/').pop();
    return files[name] ? { ok: true, status: 200, arrayBuffer: async () => files[name] } : { ok: false, status: 404 };
  };
}
// decoding: the "photo" is just the name of a drawn map; 1400 x 1000 like the maps
const decodeImage = async (name) => ({ rgba: new Uint8ClampedArray(1400 * 1000 * 4), h: 1400, w: 1000,
  fullH: 1400 * 3, fullW: 1000 * 3, name });
const personOf = (p) => ({ sex: p.sex, heightCm: p.height_cm, weightKg: p.weight_kg ?? null,
  ageRange: p.age_range ?? null, heightKind: p.height_kind ?? 'measured', clothing: p.clothing ?? null });

test('on the phone: the same document as Python, plus the photo details', async () => {
  const c = cases[0];
  const log = []; log.photo = [c.front, c.side];
  let fetches = 0;
  const fetch = site();
  const counted = (u) => { fetches += 1; return fetch(u); };
  const pkg = await loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt(c.z, log), fetch: counted });
  const loaded = fetches;
  const real = globalThis.fetch;
  globalThis.fetch = () => { throw new Error('the device backend must not use the network'); };
  let doc;
  try {
    doc = await createMeasure({ kind: 'device', pkg, decodeImage })(c.front, c.side, personOf(c.person));
  } finally { globalThis.fetch = real; }
  assert.equal(fetches, loaded);
  assert.deepEqual(log[0], ['seg', [1, 3, 1400, 1000]]);
  assert.deepEqual(log[2], ['model', [1, 5, config.network.img_h, config.network.img_w], [1, 25]]);
  assert.equal(doc.inputs.side_facing, 'right');
  assert.deepEqual(doc.measurements, c.doc.measurements);
  assert.deepEqual(doc.retake, c.doc.retake);
  assert.deepEqual(doc.warnings.slice(0, c.doc.warnings.length), c.doc.warnings);
});

test('on the phone: a bad photo is refused with one reason per problem', async () => {
  const c = cases[0];
  const log = []; log.photo = ['two_people', 'side_left'];
  const pkg = await loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt(c.z, log), fetch: site() });
  await assert.rejects(createMeasure({ kind: 'device', pkg, decodeImage })('a', 'b', personOf(c.person)),
    (e) => e instanceof Refused && e.reasons.length >= 1 && e.reasons.every((r) => r.startsWith('front photo: ')));
});

test('on the phone: a refused person and a photo of the wrong size', async () => {
  const c = cases[0];
  const log = []; log.photo = ['front_ok', 'side_right'];
  const pkg = await loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt(c.z, log), fetch: site() });
  await assert.rejects(createMeasure({ kind: 'device', pkg, decodeImage })('a', 'b', { ...personOf(c.person), ageRange: '15-17' }),
    (e) => e instanceof Refused && /adults only/.test(e.reasons[0]));
  const small = async () => ({ rgba: new Uint8ClampedArray(4), h: 1, w: 1, fullH: 400, fullW: 300 });
  await assert.rejects(createMeasure({ kind: 'device', pkg, decodeImage: small })('a', 'b', personOf(c.person)),
    (e) => e instanceof Refused && e.reasons[0] === "photo too small (300x400): use the phone camera's normal size");
});

test('a model file that does not match the manifest is refused', async () => {
  await assert.rejects(loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt([], []),
    fetch: site({ 'bodym_r4.fp16.onnx': enc('half a file') }) }), /does not match MANIFEST.json/);
  await assert.rejects(loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt([], []),
    fetch: async () => ({ ok: false, status: 404 }) }), /MANIFEST.json: download failed \(HTTP 404\)/);
});

test('through the server: fields, key, refusals and errors', async () => {
  let sent;
  const answer = (status, body) => async (url, init) => { sent = { url: String(url), init }; return { ok: status < 300, status, json: async () => body }; };
  const be = (status, body) => ({ kind: 'server', url: 'https://api.example/', apiKey: 'test-key', fetch: answer(status, body) });
  const person = { sex: 'female', heightCm: 170, weightKg: null, heightKind: 'stated' };
  const blob = new Blob(['x']);
  assert.deepEqual(await createMeasure(be(200, { schema: 'anthro-output/1' }))(blob, blob, person, { front: { pitch: 2, roll: 1 } }),
    { schema: 'anthro-output/1' });
  assert.equal(sent.url, 'https://api.example/v1/measure');
  assert.equal(sent.init.headers['X-API-Key'], 'test-key');
  assert.equal(sent.init.body.get('height_kind'), 'stated');
  assert.equal(sent.init.body.get('front_pitch'), '2');
  assert.equal(sent.init.body.get('weight_kg'), null);
  await assert.rejects(createMeasure(be(422, { error: 'refused', reasons: ['front photo: x'] }))(blob, blob, person),
    (e) => e instanceof Refused && e.reasons[0] === 'front photo: x');
  await assert.rejects(createMeasure(be(401, { detail: 'missing or wrong X-API-Key' }))(blob, blob, person), /401: missing/);
  assert.throws(() => createMeasure({ kind: 'cloud' }), /unknown backend/);
});

test('reasons are split like the server splits them', () => {
  assert.deepEqual(splitReasons('front photo: a; b'), ['front photo: a', 'front photo: b']);
  assert.deepEqual(splitReasons('height 250.0 cm is outside 100-230 cm; weight x'), ['height 250.0 cm is outside 100-230 cm; weight x']);
});

test('RGBA to the segmenter layout', () => {
  assert.deepEqual([...toCHW(Uint8Array.from([1, 2, 3, 255, 4, 5, 6, 255]), 1, 2)], [1, 4, 2, 5, 3, 6]);
});

test('tilt from the motion sensor reaches the photo checks on the phone', async () => {
  const c = cases[0];
  const log = []; log.photo = ['front_ok', 'side_right'];
  const pkg = await loadPackage({ baseUrl: 'https://app.example/model/', ort: fakeOrt(c.z, log), fetch: site() });
  await assert.rejects(createMeasure({ kind: 'device', pkg, decodeImage })('a', 'b', personOf(c.person),
    { front: { pitch: 7.5, roll: 2.5 } }), (e) => e instanceof Refused && /the phone was tilted/.test(e.reasons.join(' ')));
});
