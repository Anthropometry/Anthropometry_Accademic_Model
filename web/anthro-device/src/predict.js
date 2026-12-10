/**
 * From the two BodyM canvases + the person to the `anthro-output/1` document, given a `runModel` function
 * that returns the network output z (standardised). Port of src/anthro/predict.py (person checks, model
 * inputs, retake checks, sanity checks), suppliers.py (input, photo model, ANSUR, mix, outline estimates,
 * routing), ansur.py (formula evaluation), geometry_rough.py (under-bust, high hip, knee) and output.py.
 *
 * Why a separate runModel: the same code runs with ONNX Runtime Web on the phone and with a stub in tests,
 * so every rule here is tested without model files. Everything the Python reads from the checkpoint, the
 * evaluation report, the formula file and the catalogue comes from `model_config.json` (S9 export).
 *
 * Messages are word for word the Python ones, so the app shows the same text whichever backend answered.
 *
 * Challenges: Python number formatting (`:.1f`, `:g`, round half to even) is reproduced by small helpers.
 */
import { CANVAS, cropPadResize, toBool } from './photo.js';
import * as geo from './geometry.js';

export const SCHEMA = 'anthro-output/1';
export const HEIGHT_AGREEMENT_CM = 2.0;
export const HEIGHT_LIMITS_CM = [100.0, 230.0];
export const WEIGHT_LIMITS_KG = [20.0, 250.0];
export const HEIGHT_TRAIN_RANGE_CM = [141.0, 197.2];
export const WEIGHT_TRAIN_RANGE_KG = [28.7, 184.5];
export const RANGE_MARGIN = 0.25;
export const IMPLAUSIBLE_HEIGHT_GAP_CM = 10.0;
export const RETAKE_LEVELS = ['chest', 'waist', 'hip'];
export const ADULT_RANGES = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+'];
export const CHILD_RANGES = ['8-9', '10-12', '13-14', '15-17'];
const MIN_AREA = 0.01, MAX_AREA = 0.6;
const UNDERBUST_OFFSET = 0.045, KNEE_FROM_FLOOR_TEXTBOOK = 0.285, MIN_LEG_CM = 5.0;

export const FIXED_WARNINGS = [
  'everyday clothing has not been tested: BodyM photos are of tight clothing',
  'not yet validated on Ghanaian bodies: trained on BodyM (US adults)',
];
const BMI_WARNING = 'BMI 35 or more: the model is less accurate for this group (docs/RESULTS.md)';
const BLACK_WARNING = 'inseam and hip use formulas fitted on the Black participants of a US Army survey ' +
  '(the closest group available for Ghanaian users); replaced once Ghanaian tape data exists';
const ANSUR_BASIS = 'ANSUR II held-out (5 folds by person), photo-model-sized input noise';
const BASIC = ['height_cm', 'weight_kg', 'bmi'];

// BodyM name -> app code and definition match (catalog.BODYM_TO_CODE, D-047)
export const BODYM_TO_CODE = {
  height: { '*': ['height', 'same'] },
  waist: { '*': ['waist_girth', 'differs'] },
  chest: { male: ['chest_girth', 'presumed'], female: ['bust_girth', 'presumed'] },
  hip: { '*': ['hip_girth', 'differs'] },
  'shoulder-breadth': { '*': ['shoulder_width', 'differs'] },
  'arm-length': { '*': ['arm_length', 'presumed'] },
  bicep: { '*': ['upper_arm_girth', 'presumed'] },
  wrist: { '*': ['wrist_girth', 'presumed'] },
  thigh: { '*': ['thigh_girth', 'presumed'] },
  calf: { '*': ['calf_girth', 'presumed'] },
};
const ROUGH_FLAGS = { underbust_girth: 'outline_below_chest', high_hip_girth: 'outline_between_waist_and_hip',
  knee_girth: 'outline_knee_one_leg' };

export class PredictError extends Error {}

// ------------------------------------------------------------------------------------ Python formatting

/** Python round(x, nd): correct rounding of the exact binary value; exact ties go to even. */
export function pyRound(x, nd = 0) {
  if (!Number.isFinite(x)) return x;
  const exact = Math.abs(x).toFixed(nd + 60);          // the exact decimal expansion of the double
  const cut = exact.length - 60;
  const rest = exact.slice(cut);
  const keep = Number(exact.slice(0, cut));
  let r;
  if (/^50*$/.test(rest)) {                            // exact tie: to even
    const last = Number(exact.slice(0, cut).replace('.', '').slice(-1));
    r = last % 2 === 0 ? keep : keep + 10 ** -nd;
    r = Number(r.toFixed(nd));
  } else r = rest[0] >= '5' ? Number((keep + 10 ** -nd).toFixed(nd)) : keep;
  return x < 0 ? -r : r;
}
const f1 = (x) => pyRound(x, 1).toFixed(1);
/** Python f"{x:g}" for the values used here. */
const g = (x) => String(Number(x.toPrecision(6)));
/** Python str(float): 250.0 -> "250.0" */
const pyFloat = (x) => (Number.isInteger(x) ? x.toFixed(1) : String(x));

// ------------------------------------------------------------------------------------------- the estimate

function est(value_cm, source, quality, definition_match = null, expected_error_cm = null, error_basis = null,
  flags = []) {
  return { value_cm, source, quality, definition_match, expected_error_cm, error_basis, flags: [...flags] };
}
const NOT_AVAILABLE = () => est(null, null, 'not_available');

function toDict(e) {
  return {
    value_cm: e.value_cm === null ? null : pyRound(e.value_cm, 1),
    source: e.source, quality: e.quality, definition_match: e.definition_match,
    expected_error_cm: e.expected_error_cm === null ? null : pyRound(e.expected_error_cm, 2),
    error_basis: e.error_basis, flags: [...e.flags],
  };
}

// ------------------------------------------------------------------------------------------- catalogue

export function checkPerson(sex, ageRange) {
  if (sex !== 'female' && sex !== 'male') throw new PredictError(`sex must be 'female' or 'male', not '${sex}'`);
  if (ageRange === null || ageRange === undefined) return;
  if (CHILD_RANGES.includes(ageRange)) {
    throw new PredictError(`age range ${ageRange}: this model is for adults only (18+); ` +
      'it was trained on adults and has not been tested on children');
  }
  if (!ADULT_RANGES.includes(ageRange)) {
    throw new PredictError(`unknown age range '${ageRange}'; expected one of ${ADULT_RANGES.join(', ')}`);
  }
}

export function codesFor(catalogue, sex, ageRange = null) {
  checkPerson(sex, ageRange);
  return Object.values(catalogue).filter((m) => m.sexes.includes(sex)).map((m) => m.code);
}

function checkInputs(heightCm, weightKg) {
  const problems = [], warnings = [];
  const [hl, hh] = HEIGHT_LIMITS_CM;
  if (!(hl <= heightCm && heightCm <= hh)) problems.push(`height ${pyFloat(heightCm)} cm is outside ${g(hl)}-${g(hh)} cm`);
  else if (!(HEIGHT_TRAIN_RANGE_CM[0] <= heightCm && heightCm <= HEIGHT_TRAIN_RANGE_CM[1])) {
    warnings.push('height is outside the training range: treat results with caution');
  }
  if (weightKg !== null && weightKg !== undefined) {
    const [wl, wh] = WEIGHT_LIMITS_KG;
    if (!(wl <= weightKg && weightKg <= wh)) problems.push(`weight ${pyFloat(weightKg)} kg is outside ${g(wl)}-${g(wh)} kg`);
    else if (!(WEIGHT_TRAIN_RANGE_KG[0] <= weightKg && weightKg <= WEIGHT_TRAIN_RANGE_KG[1])) {
      warnings.push('weight is outside the training range: treat results with caution');
    }
  }
  return { problems, warnings };
}

/** predict._person: checks, typical weight when none, BMI warning. */
export function makePerson(config, p) {
  const { sex, ageRange = null, heightCm, weightKg = null, heightKind = 'measured', clothing = null } = p;
  let weightKind = p.weightKind || 'stated';
  checkPerson(sex, ageRange);
  const c = checkInputs(heightCm, weightKg);
  if (c.problems.length) throw new PredictError(c.problems.join('; '));
  const warnings = [...c.warnings];
  let w = weightKg;
  if (w === null || w === undefined) {
    const fit = config.typical_weight?.[sex];
    if (!fit) throw new PredictError('this model has no typical-weight fit: give the weight');
    w = fit.intercept + fit.slope * heightCm;
    weightKind = 'assumed';
    warnings.unshift(`weight not given: a typical weight for this height and sex was used (${f1(w)} kg); ` +
      'girths may be off for anyone heavier or lighter than typical');
  }
  if (w / (heightCm / 100) ** 2 >= 35) warnings.push(BMI_WARNING);
  const person = { sex, age_range: ageRange, height_cm: Number(heightCm), height_kind: heightKind,
    weight_kg: pyRound(Number(w), 1), weight_kind: weightKind, clothing };
  return { person, warnings };
}

// ------------------------------------------------------------------------------------ network inputs

function checkSilhouette(mask) {
  let s = 0;
  for (const v of mask) s += v;
  const area = s / mask.length;
  const problems = [];
  if (area < MIN_AREA) problems.push(`almost no body visible (${(area * 100).toFixed(1)}% of the image)`);
  else if (area > MAX_AREA) problems.push(`body fills ${(area * 100).toFixed(0)}% of the image: too close, or not a silhouette`);
  return problems;
}

/**
 * predict.model_inputs on two canvases (Uint8Array 960 x 720, 0/255).
 * @returns {{x: Float32Array, xDims: number[], g: Float32Array, reasons: string[], table: object|null}}
 */
export function modelInputs(config, frontCanvas, sideCanvas, person) {
  const [H, W] = CANVAS;
  const front = toBool(frontCanvas), side = toBool(sideCanvas);
  for (const [name, m] of [['front', front], ['side', side]]) {
    const p = checkSilhouette(m);
    if (p.length) throw new PredictError(`${name} silhouette: ` + p.join('; '));
  }
  const { img_h: h, img_w: w, n_geo: nGeo } = config.network;
  const x = new Float32Array(5 * h * w);
  [front, side].forEach((m, c) => {
    const im = cropPadResize(m, H, W, h, w);
    for (let i = 0; i < h * w; i++) x[c * h * w + i] = Math.fround(im[i] / 255);
  });
  const xs = config.x_scaler;
  const num = [Math.fround((person.height_cm - xs.mean[0]) / xs.std[0]),
    Math.fround((person.weight_kg - xs.mean[1]) / xs.std[1]), person.sex === 'male' ? 1 : 0];
  num.forEach((v, k) => x.fill(v, (2 + k) * h * w, (3 + k) * h * w));
  const reasons = [];
  let gv = new Float32Array(0), table = null;
  const geoFit = config.geo_fit;
  if (geoFit && nGeo) {
    let m = null;
    try {
      m = geo.measurePair(frontCanvas, sideCanvas, H, W, person.height_cm);
    } catch (e) {
      if (!(e instanceof geo.GeometryError)) throw e;
      reasons.push(`the outline could not be measured (${e.message}): retake the photos`);
    }
    const t = geo.levelTable(m, person, geoFit.params);
    gv = geo.featureVector(t, geoFit);
    if (m && !geo.featuresInRange(t, geoFit)) {
      reasons.push('the outline gave measurements far outside anything seen in training (often the ' +
        'head, feet or an arm missing from the outline, or something extra included): retake the photos');
    }
    const merged = ['chest', 'waist'].filter((lv) => m && t[`${lv}_merge`] > 0.5);
    if (merged.length) {
      reasons.push(`the arms touch the body at the ${merged.join(' and ')} in the front photo: hold ` +
        'the arms away from the body (about 45 degrees) with a clear gap at the waist');
    }
    table = geo.applyCorrection(t, geoFit);
    if (m && !t.geo_ok) reasons.push('chest, waist or hip level could not be found on the outline: retake the photos');
  }
  return { x, xDims: [1, 5, h, w], g: gv, reasons, table };
}

// --------------------------------------------------------------------------------- outline estimates

function runs(row) {
  const out = [];
  let start = -1;
  for (let x = 0; x <= row.length; x++) {
    const v = x < row.length && row[x];
    if (v && start < 0) start = x;
    if (!v && start >= 0) { out.push([start, x - start]); start = -1; }
  }
  return out;
}

function kCorr(geoFit, level, dw, bmi, male, fullness, merge) {
  const co = geoFit.correction[level];
  const X = [dw, bmi, male, fullness, merge].map((v) => (Number.isNaN(v) ? 0 : v));
  let k = co.intercept;
  for (let i = 0; i < 5; i++) k += X[i] * co.coef[i];
  return k;
}

function prepareRows(mask, h, w, heightCm) {
  let top = -1, bottom = -1;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { if (top < 0) top = y; bottom = y; break; }
  if (top < 0) throw new geo.GeometryError('no body found in the silhouette (fewer than 50 body rows)');
  return { top, bottom, cmPerPx: heightCm / (bottom - top + 1) };
}

/** geometry_rough.estimate: {code: [value|null, why]} for under-bust, high hip and knee. */
export function roughEstimates(frontCanvas, sideCanvas, person, geoFit, kneeFromFloor) {
  const codes = ['underbust_girth', 'high_hip_girth', 'knee_girth'];
  if (!geoFit) return {};
  const [H, W] = CANVAS;
  const h = person.height_cm, wkg = person.weight_kg;
  let p;
  try {
    p = geo.measurePair(frontCanvas, sideCanvas, H, W, h);
  } catch (e) {
    if (!(e instanceof geo.GeometryError)) throw e;
    return Object.fromEntries(codes.map((c) => [c, [null, `outline could not be measured (${e.message})`]]));
  }
  const lv = geo.levels(p, geoFit.params);
  const bmi = wkg / (h / 100) ** 2, male = person.sex === 'male' ? 1 : 0;
  // Python's profile keeps the volume as float64 here (no one-row cache in between)
  const full = (wkg / geo.BODY_DENSITY_KG_PER_L) / Math.max(p.sil_volume_l_raw ?? p.sil_volume_l, 1e-6);
  const at = (r) => {
    const w = p.w_cm[r], d = p.d_cm[r];
    return w > 0 && d > 0 ? [w, d, p.n_runs[r] < 3 ? 1 : 0] : null;
  };
  const out = {};
  let m = at(Math.min(lv.rows.chest + pyRound(UNDERBUST_OFFSET * geo.N_ROWS), geo.N_ROWS - 1));
  if (m && lv.valid) {
    const [w, d, merge] = m;
    out.underbust_girth = [kCorr(geoFit, 'chest', d / w, bmi, male, full, merge) * geo.ramanujan(w / 2, d / 2),
      'outline ellipse below the chest level x chest correction'];
  } else out.underbust_girth = [null, 'no torso outline below the chest level'];
  m = at(Math.floor((lv.rows.waist + lv.rows.hip) / 2));
  if (m && lv.valid) {
    const [w, d, merge] = m;
    const k = (kCorr(geoFit, 'waist', d / w, bmi, male, full, merge) +
      kCorr(geoFit, 'hip', d / w, bmi, male, full, merge)) / 2;
    out.high_hip_girth = [k * geo.ramanujan(w / 2, d / 2), 'outline ellipse halfway between waist and hip x mean correction'];
  } else out.high_hip_girth = [null, 'no torso outline between the waist and hip levels'];
  // knee: one leg at (1 - knee_from_floor) of body height from the head
  const fm = toBool(frontCanvas), sm = toBool(sideCanvas);
  const from = 1.0 - kneeFromFloor;
  const f = prepareRows(fm, H, W, h), s = prepareRows(sm, H, W, h);
  const fy = Math.trunc(pyRound(f.top + from * (f.bottom - f.top)));
  const sy = Math.trunc(pyRound(s.top + from * (s.bottom - s.top)));
  const legs = runs(fm.subarray(fy * W, fy * W + W)).map(([, n]) => n * f.cmPerPx).filter((v) => v >= MIN_LEG_CM);
  if (legs.length < 2) out.knee_girth = [null, 'legs touch (or only one leg visible) at knee height in the front photo'];
  else {
    const two = legs.sort((a, b) => a - b).slice(-2);
    const w = (two[0] + two[1]) / 2;
    const side = runs(sm.subarray(sy * W, sy * W + W)).map(([, n]) => n * s.cmPerPx);
    out.knee_girth = side.length ? [geo.ramanujan(w / 2, Math.max(...side) / 2), 'outline ellipse at knee height, one leg, no correction']
      : [null, 'no leg found at knee height in the side photo'];
  }
  return out;
}

// ------------------------------------------------------------------------------------------- suppliers

function ansurInputs(person, photo) {
  const h = person.height_cm, w = person.weight_kg;
  return { height_cm: h, weight_kg: w, bmi: w / (h / 100) ** 2, ...photo };
}
function ansurApply(f, person, photo) {
  const v = ansurInputs(person, photo);
  let s = 0;
  f.inputs.forEach((n, i) => { s += f.coef[i] * v[n]; });
  return f.intercept + s;
}

function suppliersFor(ctx, config, rough) {
  const { person } = ctx;
  const res = {};
  // input: a measured height
  res.input = person.height_kind === 'measured' ? { height: est(person.height_cm, 'input', 'measured', 'same') } : {};
  // photo model
  const pm = {};
  for (const [name, value] of Object.entries(ctx.bodym)) {
    const rule = BODYM_TO_CODE[name];
    if (!rule) continue;
    const [code, match] = rule[person.sex] || rule['*'] || [null, null];
    if (!code) continue;
    const err = ctx.errors[name] ?? null;
    pm[code] = est(value, 'photo_model', 'measured', match, err, err !== null ? ctx.errorBasis : null, ctx.flags);
  }
  if (pm.height && person.height_kind === 'stated') {
    const lo = person.height_cm - HEIGHT_AGREEMENT_CM, hi = person.height_cm + HEIGHT_AGREEMENT_CM;
    if (!(lo <= pm.height.value_cm && pm.height.value_cm <= hi)) {
      pm.height.value_cm = Math.min(Math.max(pm.height.value_cm, lo), hi);
      pm.height.flags = [...pm.height.flags, 'held_within_2cm_of_stated'];
    }
  }
  res.photo_model = pm;
  const doc = config.ansur_formulas;
  if (doc) {
    const an = {};
    for (const [code, bySex] of Object.entries(doc.formulas)) {
      let f = bySex[person.sex];
      if (!f) continue;
      const alt = doc.black_fitted?.[code]?.[person.sex];
      const black = !!(doc.prefer_black_fitted && alt && alt.kept);
      if (black) f = alt;
      if (f.inputs.some((n) => !BASIC.includes(n) && !(n in ctx.bodym))) continue;
      const value = ansurApply(f, person, ctx.bodym);
      const flags = [...ctx.flags, ...(black ? ['fitted_on_ansur_black_participants'] : [])];
      const [lo, hi] = f.range_cm;
      if (!(lo <= value && value <= hi)) flags.push('outside_formula_range');
      an[code] = est(value, 'ansur', 'derived', f.definition_match, f.mae_cm, ANSUR_BASIS, flags);
    }
    res.ansur = an;
    const mx = {};
    for (const [name, m] of Object.entries(doc.mix || {})) {
      if (!m.kept || !(name in ctx.bodym)) continue;
      const rule = BODYM_TO_CODE[name];
      const [code, match] = rule[person.sex] || rule['*'];
      const gb = doc.girth_basic[name][person.sex];
      const a = ansurApply({ ...gb, inputs: BASIC }, person, {});
      const [ca, cb, cc] = m.coef;
      const value = m.intercept + ca * ctx.bodym[name] + cb * a + cc * (person.sex === 'male' ? 1 : 0);
      const tb = m.testB?.mix;
      mx[code] = est(value, 'mix', 'measured', match, tb ? tb.mae_cm : null,
        tb ? 'BodyM testB, per-person average error (photo model + ANSUR mix)' : null, ctx.flags);
    }
    res.mix = mx;
  }
  const geom = {};
  for (const [code, [v]] of Object.entries(rough)) {
    if (v !== null) geom[code] = est(v, 'geometry', 'rough', 'presumed', null, null, [...ctx.flags, ROUGH_FLAGS[code] || 'outline']);
  }
  res.geometry = geom;
  return res;
}

function route(ctx, config, results) {
  const routing = Object.fromEntries(Object.entries(config.routing).filter(([k]) => !k.startsWith('_')));
  const chosen = {};
  for (const code of codesFor(config.catalogue, ctx.person.sex, ctx.person.age_range)) {
    const name = (routing[code] || []).find((n) => results[n] && code in results[n]);
    chosen[code] = name ? results[name][code] : NOT_AVAILABLE();
  }
  return chosen;
}

/** predict.sanity_checks */
export function sanityChecks(catalogue, estimates, sex, rough) {
  const out = { ...estimates }, notes = [];
  const codes = codesFor(catalogue, sex);
  for (const [code, [value, why]] of Object.entries(rough)) {
    if (value === null && codes.includes(code)) notes.push(`${catalogue[code].label.toLowerCase()} not available: ${why}`);
  }
  for (const [code, e] of Object.entries(estimates)) {
    if (e.value_cm === null || (e.quality === 'measured' && e.source === 'input')) continue;
    const [lo, hi] = catalogue[code].adult_range_cm;
    const label = catalogue[code].label.toLowerCase();
    if (!(lo * (1 - RANGE_MARGIN) <= e.value_cm && e.value_cm <= hi * (1 + RANGE_MARGIN))) {
      out[code] = NOT_AVAILABLE();
      const what = e.quality === 'rough' ? 'the outline' : 'the model';
      notes.push(`${label} withheld: ${what} gave ${f1(e.value_cm)} cm, outside the adult range ${lo}-${hi} cm`);
    } else if (!(lo <= e.value_cm && e.value_cm <= hi)) {
      notes.push(`${label}: ${f1(e.value_cm)} cm is just outside the usual adult range ${lo}-${hi} cm; check it with a tape`);
    }
  }
  const v = (code) => (out[code] && out[code].value_cm !== null && out[code].value_cm !== undefined ? out[code].value_cm : null);
  const checks = [
    ['underbust_girth', (u) => v('bust_girth') === null || u < v('bust_girth'), 'under-bust came out larger than bust'],
    ['high_hip_girth', (x) => (v('waist_girth') === null || x > v('waist_girth')) && (v('hip_girth') === null || x < v('hip_girth')),
      'high hip came out outside the waist-to-hip range'],
  ];
  for (const [code, ok, rule] of checks) {
    const e = out[code];
    if (e && e.quality === 'rough' && !ok(e.value_cm)) {
      out[code] = { ...e, flags: [...e.flags, 'order_check_failed'] };
      notes.push(`${catalogue[code].label.toLowerCase()}: ${rule}. This can be a real body shape (for ` +
        'example a belly larger than the hips) or an outline error: check it with a tape');
    }
  }
  return { estimates: out, notes };
}

function heightWarnings(person, modelHeight) {
  const gap = modelHeight - person.height_cm;
  if (Math.abs(gap) < HEIGHT_AGREEMENT_CM) return [];
  if (person.height_kind === 'measured') {
    return [`the photo model's height (${f1(modelHeight)} cm) is ${f1(Math.abs(gap))} cm from the tape ` +
      'height: check the typed height and that the photos show the whole body, camera level'];
  }
  return [`the photo model's height (${f1(modelHeight)} cm) was more than ${g(HEIGHT_AGREEMENT_CM)} cm ` +
    `from the stated height; reported as ${f1(person.height_cm + (gap > 0 ? 2 : -2))} cm (held within 2 cm)`];
}

function retakeCheck(values, table, threshold) {
  if (!table || threshold === null || threshold === undefined || !table.geo_ok) return [];
  let worst = null, gap = -1;
  for (const lv of RETAKE_LEVELS) {
    const d = Math.abs(table[`${lv}_C_hat`] - values[lv]);
    if (d > gap) { gap = d; worst = lv; }
  }
  return gap > threshold ? [`outline geometry and photo model disagree on ${worst} by ${f1(gap)} cm ` +
    `(limit ${f1(threshold)} cm): retake the photos`] : [];
}

/**
 * The whole document from two canvases.
 * @param {object} config model_config.json
 * @param {(x: Float32Array, xDims: number[], g: Float32Array) => Promise<Float32Array>|Float32Array} runModel
 */
export async function predictFromCanvases(config, frontCanvas, sideCanvas, personIn, runModel, now = new Date()) {
  const { person, warnings } = makePerson(config, personIn);
  const { x, xDims, g: gv, reasons, table } = modelInputs(config, frontCanvas, sideCanvas, person);
  const z = await runModel(x, xDims, gv);
  const ys = config.y_scaler, names = config.network.output;
  const values = Object.fromEntries(names.map((n, i) => [n, z[i] * ys.std[i] + ys.mean[i]]));

  const report = config.expected_errors;
  let errors = {}, basis = null, threshold = null;
  if (!report) warnings.push('no evaluation report found next to the checkpoint: expected errors are not shown');
  else {
    for (const r of report.table) errors[r.index] = Number(r.photo_MAE_cm);
    basis = 'BodyM testB, per-person average error';
    threshold = report.retake?.threshold_cm ?? null;
  }
  reasons.push(...retakeCheck(values, table, threshold));
  warnings.push(...heightWarnings(person, values.height));

  const ctx = { person, bodym: values, flags: person.weight_kind === 'assumed' ? ['weight_assumed'] : [], errors,
    errorBasis: basis };
  const formulas = config.ansur_formulas;
  const kneeRatio = formulas?.level_ratios?.knee_from_floor ?? KNEE_FROM_FLOOR_TEXTBOOK;
  const rough = roughEstimates(frontCanvas, sideCanvas, person, config.geo_fit, kneeRatio);
  let estimates = route(ctx, config, suppliersFor(ctx, config, rough));
  const sc = sanityChecks(config.catalogue, estimates, person.sex, rough);
  estimates = sc.estimates;
  warnings.push(...sc.notes);
  if (sc.notes.some((n) => n.includes('withheld') && n.includes('the model gave'))) {
    reasons.push('some measurements came out impossible and were withheld: retake the photos with the ' +
      'whole body in view, head to feet, and nothing covering the outline');
  }
  if (Math.abs(values.height - person.height_cm) > IMPLAUSIBLE_HEIGHT_GAP_CM) {
    reasons.push(`the photos do not match the given height (more than ${g(IMPLAUSIBLE_HEIGHT_GAP_CM)} cm apart): ` +
      'check the typed height and retake with the whole body in view');
  }
  if (Object.values(estimates).some((e) => e.flags.includes('fitted_on_ansur_black_participants'))) warnings.push(BLACK_WARNING);
  const modelVersion = `${config.model_version} (anthro ${config.package_version}, on device)`;
  return buildOutput(config, person, estimates, reasons, [...warnings, ...FIXED_WARNINGS], modelVersion, now);
}

export function buildOutput(config, person, estimates, reasons, warnings, modelVersion, now = new Date()) {
  const codes = codesFor(config.catalogue, person.sex, person.age_range);
  return {
    schema: SCHEMA,
    catalogue: config.catalogue_version,
    model_version: modelVersion,
    created_at: now.toISOString().replace(/\.\d+Z$/, 'Z'),
    person: { ...person },
    retake: { flag: reasons.length > 0, reasons: [...reasons] },
    warnings: [...new Set(warnings)],
    measurements: Object.fromEntries(codes.map((c) => [c, toDict(estimates[c] || NOT_AVAILABLE())])),
  };
}
