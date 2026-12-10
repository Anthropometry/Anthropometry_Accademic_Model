// S9 stage 3: given the same network output, the phone code must make the same `anthro-output/1` document
// as Python's predict (scripts/make_golden_s9.py --stage3: a small model trained on fake data).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { silhouette } from '../src/photo.js';
import { predictFromCanvases, PredictError, pyRound, modelInputs, makePerson } from '../src/predict.js';

const dir = new URL('./golden/', import.meta.url);
const photoCases = Object.fromEntries(JSON.parse(readFileSync(new URL('cases.json', dir))).map((c) => [c.name, c]));
const { config, cases } = JSON.parse(readFileSync(new URL('predict_cases.json', dir)));
const canvases = {};
const canvas = (name) => {
  if (!canvases[name]) {
    const c = photoCases[name];
    const b = gunzipSync(readFileSync(new URL(c.prob, dir)));
    canvases[name] = silhouette(new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4), c.h, c.w, c.view,
      c.bodym_side, null).mask;
  }
  return canvases[name];
};
const personOf = (p) => ({ sex: p.sex, heightCm: p.height_cm, weightKg: p.weight_kg ?? null,
  ageRange: p.age_range ?? null, heightKind: p.height_kind ?? 'measured', clothing: p.clothing ?? null });

cases.forEach((c, i) => {
  test(`document ${i}: ${c.front} + ${c.side}, ${JSON.stringify(c.person)}`, async () => {
    const run = (x, dims, g) => {
      assert.deepEqual(dims, [1, 5, config.network.img_h, config.network.img_w]);
      assert.equal(g.length, config.network.n_geo);
      return Float32Array.from(c.z);
    };
    const go = () => predictFromCanvases(config, canvas(c.front), canvas(c.side), personOf(c.person), run,
      new Date('2026-12-10T09:00:00.123Z'));
    if (c.error) {
      await assert.rejects(go, (e) => e instanceof PredictError && e.message === c.error);
      return;
    }
    const doc = await go();
    assert.equal(doc.created_at, '2026-12-10T09:00:00Z');
    assert.match(doc.model_version, /on device/);
    delete doc.created_at;
    delete doc.model_version;
    assert.deepEqual(doc, c.doc);
  });
});

test('python rounding: ties go to even, everything else to nearest', () => {
  assert.equal(pyRound(0.5), 0);
  assert.equal(pyRound(1.5), 2);
  assert.equal(pyRound(2.675, 2), 2.67);     // binary value is below the tie, as in Python
  assert.equal(pyRound(-1.25, 1), -1.2);
  assert.equal(pyRound(3.14159, 2), 3.14);
});

test('a silhouette that is almost empty is refused before the model runs', () => {
  const blank = new Uint8Array(960 * 720);
  const { person } = makePerson(config, { sex: 'female', heightCm: 170, weightKg: 65 });
  assert.throws(() => modelInputs(config, blank, canvas('side_left'), person),
    (e) => e instanceof PredictError && e.message === 'front silhouette: almost no body visible (0.0% of the image)');
});

test('no typical-weight fit and no weight: refused', () => {
  assert.throws(() => makePerson({ ...config, typical_weight: null }, { sex: 'male', heightCm: 180 }), PredictError);
});
