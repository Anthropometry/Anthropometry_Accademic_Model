// S9 stage 1: the JavaScript photo steps must match Python exactly on the golden cases
// (scripts/make_golden_s9.py: drawn people, no real photos).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import { silhouette, cropPadResize, toBool, PhotoError, CANVAS } from '../src/photo.js';
import { resizeBilinear, roundHalfEven, coefficients } from '../src/resample.js';

const dir = new URL('./golden/', import.meta.url);
const cases = JSON.parse(readFileSync(new URL('cases.json', dir)));
const sha = (u8) => createHash('sha256').update(u8).digest('hex');
const prob = (c) => {
  const b = gunzipSync(readFileSync(new URL(c.prob, dir)));
  return new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
};

for (const c of cases) {
  test(`golden: ${c.name}`, () => {
    if (c.error) {
      assert.throws(() => silhouette(prob(c), c.h, c.w, c.view, c.bodym_side, c.tilt),
        (e) => e instanceof PhotoError && e.message === c.error);
      return;
    }
    const s = silhouette(prob(c), c.h, c.w, c.view, c.bodym_side, c.tilt);
    assert.equal(s.facing, c.facing);
    assert.equal(s.mirrored, c.mirrored);
    assert.deepEqual(s.notes, c.notes);
    let sum = 0;
    for (const v of s.mask) if (v) sum++;
    assert.equal(sum, c.mask_sum, 'body pixel count');
    assert.equal(sha(s.mask), c.mask_sha256, 'canvas must be pixel-identical');
    const b = toBool(s.mask);
    assert.equal(sha(cropPadResize(b, CANVAS[0], CANVAS[1], 512, 256)), c.crop_512x256_sha256);
    assert.equal(sha(cropPadResize(b, CANVAS[0], CANVAS[1], 256, 128)), c.crop_256x128_sha256);
  });
}

test('round half to even, like Python', () => {
  assert.deepEqual([0.5, 1.5, 2.5, -0.5, 2.4, 2.6].map(roundHalfEven), [0, 2, 2, 0, 2, 3]);
});

test('resize to the same size is a copy', () => {
  const src = Uint8Array.from([1, 2, 3, 4]);
  const out = resizeBilinear(src, 2, 2, 2, 2);
  assert.deepEqual([...out], [1, 2, 3, 4]);
  assert.notEqual(out, src);
});

test('coefficients sum to one in fixed point', () => {
  const { kk, ksize } = coefficients(1000, 832);
  for (let i = 0; i < 832; i++) {
    let s = 0;
    for (let k = 0; k < ksize; k++) s += kk[i * ksize + k];
    assert.ok(Math.abs(s - 2 ** 22) <= ksize);
  }
});

test('an empty mask gives an empty network image', () => {
  assert.equal(cropPadResize(new Uint8Array(100), 10, 10, 8, 4).reduce((a, b) => a + b, 0), 0);
});
