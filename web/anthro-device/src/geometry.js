/**
 * The 25 outline features the hybrid network reads (input `g`), from the two BodyM canvases.
 * Port of src/anthro/geometry.py (profile, levels, ellipse) and src/anthro/geometry_fit.py (measure_pair,
 * single_cache, level_table, apply_correction, feature_matrix, features_in_range).
 *
 * What and why:
 * - profile: width and depth (cm) of the torso run through the body centre at 500 heights, arms excluded;
 *   counts of separate runs (arm gaps); a rough silhouette volume for "fullness"; edge softness.
 * - levels: chest just below the armpit gap, waist at the narrowest width, hip at the largest depth, inside
 *   search bands fitted on BodyM training people (`geo_fit.params`).
 * - features: per level W, D, ellipse perimeter C0, D/W, front/back split, arm-touching flag, corrected
 *   perimeter C_hat; plus fullness, edge softness, body pixel height, ok flag; standardised with
 *   `geo_fit.scaler`, missing -> 0, clipped to +-6 (D-054 follow-up).
 * - Python stores profiles and per-photo values as float32 before the float64 arithmetic; Math.fround
 *   reproduces that so the features match to the last digits.
 *
 * Challenges: numpy's round() and linspace/interp are reproduced exactly (roundHalfEven, linspace, interp).
 */
import { roundHalfEven } from './resample.js';

export const N_ROWS = 500;
export const BODY_DENSITY_KG_PER_L = 1.03;
export const LEVELS = ['chest', 'waist', 'hip'];
export const LEVEL_FEATURES = ['W', 'D', 'C0', 'C_hat', 'DW', 'side_split', 'merge'];
export const BODY_FEATURES = ['fullness', 'edge_soft', 'mask_px_height', 'geo_ok'];
export const FEATURE_LIMIT = 6.0;
export const DEFAULT_PARAMS = {
  armpit_band: [0.12, 0.40], chest_offset: 0.03, chest_fallback: 0.27,
  waist_band: [0.33, 0.47], hip_band: [0.45, 0.60],
};

export class GeometryError extends Error {}

export function featureNames() {
  const out = [];
  for (const lv of LEVELS) for (const f of LEVEL_FEATURES) out.push(`${lv}_${f}`);
  return out.concat(BODY_FEATURES);
}

function prepare(mask, h, w, heightCm) {
  let top = -1, bottom = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) if (mask[y * w + x]) { if (top < 0) top = y; bottom = y; break; }
  }
  let nRows = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { nRows++; break; }
  if (nRows < 50) throw new GeometryError('no body found in the silhouette (fewer than 50 body rows)');
  const px = bottom - top + 1;
  const a = top + Math.trunc(0.35 * px), b = top + Math.trunc(0.55 * px);
  let s = 0, c = 0;
  for (let y = a; y < Math.min(b, h); y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { s += x; c++; }
  if (!c) throw new GeometryError('no torso found between 35% and 55% of body height');
  return { mask, h, w, top, bottom, cmPerPx: heightCm / px, centre: roundHalfEven(s / c) };
}

function sampleRows(p) {
  const rows = new Int32Array(N_ROWS);
  for (let i = 0; i < N_ROWS; i++) rows[i] = roundHalfEven(p.top + ((i + 0.5) / N_ROWS) * (p.bottom - p.top));
  return rows;
}

function centreRun(p, y) {
  const { mask, w, centre } = p;
  const row = y * w;
  if (!mask[row + centre]) return [0, 0];
  let l = 0;
  while (centre - l >= 0 && mask[row + centre - l]) l++;
  let r = 0;
  while (centre + r < w && mask[row + centre + r]) r++;
  return [l, r];
}

function nRuns(p, y) {
  const row = y * p.w;
  let n = p.mask[row] ? 1 : 0;
  for (let x = 1; x < p.w; x++) if (p.mask[row + x] && !p.mask[row + x - 1]) n++;
  return n;
}

/** numpy.linspace(0, 1, n) */
export function linspace01(n) {
  const out = new Float64Array(n);
  if (n === 1) { out[0] = 0; return out; }
  const step = 1 / (n - 1);
  for (let i = 0; i < n; i++) out[i] = i * step;
  out[n - 1] = 1;
  return out;
}

/** numpy.interp for increasing xp. */
export function interp(x, xp, fp) {
  const out = new Float64Array(x.length);
  const n = xp.length;
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    if (v <= xp[0]) { out[i] = fp[0]; continue; }
    if (v >= xp[n - 1]) { out[i] = fp[n - 1]; continue; }
    let lo = 0, hi = n - 1;
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xp[mid] <= v) lo = mid; else hi = mid; }
    if (v === xp[lo]) { out[i] = fp[lo]; continue; }
    const slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo]);
    out[i] = slope * (v - xp[lo]) + fp[lo];
  }
  return out;
}

export function ramanujan(a, b) {
  return Math.PI * (3 * (a + b) - Math.sqrt((3 * a + b) * (a + 3 * b)));
}

/** geometry.edge_softness on a 0-255 canvas. */
export function edgeSoftness(raw) {
  let grey = 0, body = 0;
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (v > 25 && v < 230) grey++;
    if (v >= 128) body++;
  }
  return grey / Math.max(body, 1);
}

/** geometry.profile + geometry_fit.measure_pair on two 0/255 canvases (same size). */
export function measurePair(frontRaw, sideRaw, h, w, heightCm) {
  if (!(heightCm >= 100 && heightCm <= 230)) throw new GeometryError(`height ${heightCm} cm is outside 100-230 cm`);
  const fm = new Uint8Array(h * w), sm = new Uint8Array(h * w);
  for (let i = 0; i < h * w; i++) { fm[i] = frontRaw[i] > 127 ? 1 : 0; sm[i] = sideRaw[i] > 127 ? 1 : 0; }
  const f = prepare(fm, h, w, heightCm), s = prepare(sm, h, w, heightCm);
  const fr = sampleRows(f), sr = sampleRows(s);
  const w_cm = new Float32Array(N_ROWS), d_cm = new Float32Array(N_ROWS);
  const d_left_cm = new Float32Array(N_ROWS), d_right_cm = new Float32Array(N_ROWS);
  const n_runs = new Uint8Array(N_ROWS);
  for (let i = 0; i < N_ROWS; i++) {
    const [fl, frr] = centreRun(f, fr[i]);
    const [sl, srr] = centreRun(s, sr[i]);
    w_cm[i] = (fl > 0 ? fl + frr - 1 : 0) * f.cmPerPx;
    d_cm[i] = (sl > 0 ? sl + srr - 1 : 0) * s.cmPerPx;
    d_left_cm[i] = sl * s.cmPerPx;
    d_right_cm[i] = srr * s.cmPerPx;
    n_runs[i] = nRuns(f, fr[i]) & 255;
  }
  const rowSums = (p) => {
    const out = new Float64Array(p.bottom - p.top + 1);
    for (let y = p.top; y <= p.bottom; y++) {
      let c = 0;
      for (let x = 0; x < p.w; x++) c += p.mask[y * p.w + x];
      out[y - p.top] = c * p.cmPerPx;
    }
    return out;
  };
  const totW = rowSums(f);
  const totD = interp(linspace01(totW.length), linspace01(s.bottom - s.top + 1), rowSums(s));
  let vol = 0;
  for (let i = 0; i < totW.length; i++) vol += (Math.PI / 4) * totW[i] * totD[i] * f.cmPerPx;
  return {
    w_cm, d_cm, d_left_cm, d_right_cm, n_runs,
    // stored as float32 in Python's one-row cache (single_cache)
    mask_px_height: Math.fround(f.bottom - f.top + 1),
    sil_volume_l: Math.fround(vol / 1000),
    sil_volume_l_raw: vol / 1000,            // float64, as geometry_rough reads it straight from the profile
    edge_soft: Math.fround(edgeSoftness(frontRaw)),
  };
}

function band(lo, hi) {
  return [Math.trunc(lo * N_ROWS), Math.ceil(hi * N_ROWS)];
}

/** geometry.levels_batch for one profile. */
export function levels(m, params = null) {
  const p = { ...DEFAULT_PARAMS, ...(params || {}) };
  const { w_cm: w, d_cm: d, n_runs: runs } = m;
  const rows = {}, merge = {};
  const [a0, a1] = band(...p.armpit_band);
  let found = -1;
  for (let i = a0; i < a1 - 2 && i + 2 < N_ROWS; i++) {
    if (runs[i] >= 3 && runs[i + 1] >= 3 && runs[i + 2] >= 3) { found = i - a0; break; }
  }
  let chest = found >= 0 ? a0 + found + roundHalfEven(p.chest_offset * N_ROWS)
    : Math.trunc(p.chest_fallback * N_ROWS);
  rows.chest = Math.min(chest, N_ROWS - 1);
  merge.chest = found < 0 || runs[rows.chest] < 3;
  const [w0, w1] = band(...p.waist_band);
  let best = Infinity, bi = 0;
  for (let i = w0; i < Math.min(w1, N_ROWS); i++) {
    const v = w[i] > 0 ? w[i] : Infinity;
    if (v < best) { best = v; bi = i - w0; }
  }
  rows.waist = w0 + bi;
  const [h0, h1] = band(...p.hip_band);
  let bd = -Infinity, hi = 0;
  for (let i = h0; i < Math.min(h1, N_ROWS); i++) if (d[i] > bd) { bd = d[i]; hi = i - h0; }
  rows.hip = h0 + hi;
  let valid = true;
  for (const lv of LEVELS) {
    const r = rows[lv];
    if (lv !== 'chest') merge[lv] = runs[r] < 3;
    valid = valid && w[r] > 0 && d[r] > 0;
  }
  return { rows, merge, valid };
}

/** geometry_fit.level_table for one person. m = measurePair(...) or null (unmeasurable). */
export function levelTable(m, person, params = null) {
  const t = {};
  t.bmi = person.weight_kg / (person.height_cm / 100) ** 2;
  t.male = person.sex === 'male' ? 1 : 0;
  const zero = {
    w_cm: new Float32Array(N_ROWS), d_cm: new Float32Array(N_ROWS), d_left_cm: new Float32Array(N_ROWS),
    n_runs: new Uint8Array(N_ROWS), mask_px_height: 0, sil_volume_l: 0, edge_soft: 0,
  };
  const c = m || zero;
  const lv = levels(c, params);
  const ok = !!m && lv.valid;
  t.fullness = ok ? (person.weight_kg / BODY_DENSITY_KG_PER_L) / Math.max(c.sil_volume_l, 1e-6) : NaN;
  t.edge_soft = c.edge_soft;
  t.mask_px_height = c.mask_px_height;
  t.geo_ok = ok ? 1 : 0;
  for (const name of LEVELS) {
    const r = lv.rows[name];
    const W = c.w_cm[r], D = c.d_cm[r];
    t[`${name}_W`] = ok ? W : NaN;
    t[`${name}_D`] = ok ? D : NaN;
    t[`${name}_C0`] = ok ? ramanujan(W / 2, D / 2) : NaN;
    t[`${name}_DW`] = ok ? D / Math.max(W, 1e-6) : NaN;
    t[`${name}_side_split`] = ok ? c.d_left_cm[r] / Math.max(D, 1e-6) : NaN;
    t[`${name}_merge`] = lv.merge[name] ? 1 : 0;
  }
  return t;
}

const nan0 = (v) => (Number.isNaN(v) ? 0 : v);

/** geometry_fit.apply_correction: C_hat = k * C0 per level. */
export function applyCorrection(t, geoFit) {
  const out = { ...t };
  for (const name of LEVELS) {
    const co = geoFit.correction[name];
    const X = [t[`${name}_DW`], t.bmi, t.male, t.fullness, t[`${name}_merge`]].map(nan0);
    let k = co.intercept;
    for (let i = 0; i < X.length; i++) k += X[i] * co.coef[i];
    out[`${name}_C_hat`] = k * t[`${name}_C0`];
  }
  return out;
}

function raw(t, geoFit) {
  const c = applyCorrection(t, geoFit);
  const { mean, std } = geoFit.scaler;
  return featureNames().map((n, i) => (c[n] - mean[i]) / std[i]);
}

/** geometry_fit.feature_matrix: the network input `g` (Float32Array of 25). */
export function featureVector(t, geoFit) {
  return Float32Array.from(raw(t, geoFit), (z) => {
    if (Number.isNaN(z)) return 0;
    if (z === Infinity) return FEATURE_LIMIT;
    if (z === -Infinity) return -FEATURE_LIMIT;
    return Math.min(FEATURE_LIMIT, Math.max(-FEATURE_LIMIT, z));
  });
}

/** geometry_fit.features_in_range: false when a measured feature is infinite or beyond +-6. */
export function featuresInRange(t, geoFit) {
  return raw(t, geoFit).every((z) => Number.isNaN(z) || (Number.isFinite(z) && Math.abs(z) <= FEATURE_LIMIT));
}
