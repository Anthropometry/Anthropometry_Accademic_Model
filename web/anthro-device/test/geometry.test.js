// S9 stage 2: the 25 outline features must match Python (scripts/make_golden_s9.py, drawn people).
// With a real model_config.json (set ANTHRO_MODEL_CONFIG=path), also checks `g` against model_cases.json.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { silhouette, CANVAS } from '../src/photo.js';
import { measurePair, levelTable, applyCorrection, featureVector, featuresInRange, featureNames, interp,
  linspace01 } from '../src/geometry.js';

const dir = new URL('./golden/', import.meta.url);
const photoCases = Object.fromEntries(JSON.parse(readFileSync(new URL('cases.json', dir))).map((c) => [c.name, c]));
const geoCases = JSON.parse(readFileSync(new URL('geometry_cases.json', dir)));
const shaF32 = (a) => createHash('sha256').update(Buffer.from(Float32Array.from(a).buffer)).digest('hex');
const canvases = {};
const canvas = (name) => {
  if (!canvases[name]) {
    const c = photoCases[name];
    const b = gunzipSync(readFileSync(new URL(c.prob, dir)));
    const prob = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
    canvases[name] = silhouette(prob, c.h, c.w, c.view, c.bodym_side, null).mask;
  }
  return canvases[name];
};

// The made-up fit used by the Python generator (TEST_FIT): not r4's.
const TEST_FIT = {
  params: null,
  correction: Object.fromEntries(['chest', 'waist', 'hip'].map((lv, i) =>
    [lv, { intercept: 0.9 + 0.01 * i, coef: [0.05, 0.002, -0.01, 0.03, 0.04] }])),
  scaler: {
    mean: [...Array(3)].flatMap(() => [40.0, 30.0, 120.0, 125.0, 0.75, 0.5, 0.3]).concat([1.0, 0.01, 830.0, 0.9]),
    std: [...Array(3)].flatMap(() => [5.0, 4.0, 15.0, 15.0, 0.1, 0.05, 0.4]).concat([0.3, 0.02, 10.0, 0.3]),
  },
};
const close = (a, b, rel = 1e-6) => (a === null || b === null)
  ? a === b || (Number.isNaN(a) && b === null)
  : Math.abs(a - b) <= rel * Math.max(1, Math.abs(b));

geoCases.forEach((c, i) => {
  test(`outline features ${i}: ${c.front} + ${c.side}, ${c.person.sex}`, () => {
    const m = measurePair(canvas(c.front), canvas(c.side), CANVAS[0], CANVAS[1], c.person.height_cm);
    assert.equal(m.mask_px_height, c.profile.mask_px_height);
    // Python keeps these as float64 in measure_pair and float32 in the one-row cache the features use
    assert.equal(m.sil_volume_l, Math.fround(c.profile.sil_volume_l));
    assert.equal(m.edge_soft, Math.fround(c.profile.edge_soft));
    assert.deepEqual([...m.n_runs], c.profile.n_runs);
    assert.equal(shaF32(m.w_cm), c.profile.w_cm_sha256, 'width profile bit-identical');
    assert.equal(shaF32(m.d_cm), c.profile.d_cm_sha256, 'depth profile bit-identical');
    const t = applyCorrection(levelTable(m, c.person, TEST_FIT.params), TEST_FIT);
    for (const n of featureNames()) assert.ok(close(t[n], c.table[n]), `${n}: ${t[n]} vs ${c.table[n]}`);
    const g = featureVector(levelTable(m, c.person, null), TEST_FIT);
    g.forEach((v, k) => assert.ok(close(v, c.g_test_fit[k], 1e-6), `g[${k}] ${v} vs ${c.g_test_fit[k]}`));
    assert.equal(featuresInRange(levelTable(m, c.person, null), TEST_FIT), c.in_range_test_fit);
  });
});

test('unmeasurable outline: zeros, geo_ok 0, merge flags set (as Python single_cache(None))', () => {
  const t = levelTable(null, { height_cm: 170, weight_kg: 65, sex: 'female' });
  assert.equal(t.geo_ok, 0);
  assert.ok(Number.isNaN(t.waist_W));
  assert.equal(t.chest_merge, 1);
  const g = featureVector(t, TEST_FIT);
  assert.equal(g.length, 25);
  assert.ok(g.every(Number.isFinite));
});

test('numpy interp and linspace', () => {
  assert.deepEqual([...linspace01(5)], [0, 0.25, 0.5, 0.75, 1]);
  assert.deepEqual([...interp([0, 0.5, 1, 2], [0, 1], [10, 20])], [10, 15, 20, 20]);
});

const configPath = process.env.ANTHRO_MODEL_CONFIG;
test('real r4 fit: g matches model_cases.json', { skip: !configPath || !existsSync(configPath || '') }, () => {
  const conf = JSON.parse(readFileSync(configPath));
  const cases = JSON.parse(readFileSync(new URL('model_cases.json', dir))).cases;
  for (const c of cases) {
    const m = measurePair(canvas(c.front), canvas(c.side), CANVAS[0], CANVAS[1], c.person.height_cm);
    const g = featureVector(levelTable(m, c.person, conf.geo_fit.params), conf.geo_fit);
    g.forEach((v, k) => assert.ok(Math.abs(v - c.g[k]) <= 1e-5, `g[${k}] ${v} vs ${c.g[k]}`));
  }
});
