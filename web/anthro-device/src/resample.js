/**
 * Exact port of Pillow's BILINEAR resize for 8-bit greyscale ("L") images.
 *
 * Why exact: the Python pipeline resizes with Pillow (`to_bodym`, `crop_pad_resize`); the model was trained on
 * those pixels and S9 requires the phone's canvas to be pixel-identical. Pillow resamples with a separable
 * convolution whose support grows with the shrink factor, in fixed point (22 fractional bits), horizontal pass
 * first, each pass rounded and clipped to 0-255. This file follows Pillow's Resample.c step for step.
 */

const PRECISION_BITS = 32 - 8 - 2;
const ONE = 2 ** PRECISION_BITS;
const HALF = 2 ** (PRECISION_BITS - 1);

function bilinear(x) {
  if (x < 0) x = -x;
  return x < 1 ? 1 - x : 0;
}

/** Pillow's precompute_coeffs + normalize_coeffs_8bpc for one axis. */
export function coefficients(inSize, outSize) {
  const scale = inSize / outSize;
  const filterscale = Math.max(scale, 1.0);
  const support = 1.0 * filterscale;
  const ksize = Math.ceil(support) * 2 + 1;
  const bounds = new Int32Array(outSize * 2);
  const kk = new Int32Array(outSize * ksize);
  const k = new Float64Array(ksize);
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale;
    let ww = 0;
    const ss = 1.0 / filterscale;
    let xmin = Math.trunc(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    let xmax = Math.trunc(center + support + 0.5);
    if (xmax > inSize) xmax = inSize;
    xmax -= xmin;
    k.fill(0);
    for (let x = 0; x < xmax; x++) {
      const w = bilinear((x + xmin - center + 0.5) * ss);
      k[x] = w;
      ww += w;
    }
    for (let x = 0; x < xmax; x++) if (ww !== 0) k[x] /= ww;
    for (let x = 0; x < ksize; x++) {
      const v = k[x];
      kk[xx * ksize + x] = v < 0 ? Math.trunc(-0.5 + v * ONE) : Math.trunc(0.5 + v * ONE);
    }
    bounds[xx * 2] = xmin;
    bounds[xx * 2 + 1] = xmax;
  }
  return { bounds, kk, ksize };
}

function clip8(v) {
  if (v >= ONE * 256) return 255;
  if (v <= 0) return 0;
  return Math.floor(v / ONE);
}

/**
 * Resize an 8-bit greyscale image.
 * @param {Uint8Array} src  rows * cols, row-major
 * @returns {Uint8Array} outH * outW
 */
export function resizeBilinear(src, inH, inW, outH, outW) {
  let cur = src;
  let w = inW;
  if (outW !== inW) {
    const { bounds, kk, ksize } = coefficients(inW, outW);
    const out = new Uint8Array(inH * outW);
    for (let y = 0; y < inH; y++) {
      const row = y * inW;
      for (let xx = 0; xx < outW; xx++) {
        const xmin = bounds[xx * 2], xmax = bounds[xx * 2 + 1], base = xx * ksize;
        let ss = HALF;
        for (let x = 0; x < xmax; x++) ss += cur[row + xmin + x] * kk[base + x];
        out[y * outW + xx] = clip8(ss);
      }
    }
    cur = out;
    w = outW;
  }
  if (outH !== inH) {
    const { bounds, kk, ksize } = coefficients(inH, outH);
    const out = new Uint8Array(outH * w);
    for (let yy = 0; yy < outH; yy++) {
      const ymin = bounds[yy * 2], ymax = bounds[yy * 2 + 1], base = yy * ksize;
      for (let x = 0; x < w; x++) {
        let ss = HALF;
        for (let y = 0; y < ymax; y++) ss += cur[(ymin + y) * w + x] * kk[base + y];
        out[yy * w + x] = clip8(ss);
      }
    }
    cur = out;
  }
  return cur === src ? src.slice() : cur;
}

/** Python's round(): halves go to the even neighbour. */
export function roundHalfEven(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}
