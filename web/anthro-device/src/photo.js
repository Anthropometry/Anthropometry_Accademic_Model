/**
 * Photo steps on the phone: the person probability from the cutting-out tool -> a BodyM-like silhouette.
 * Port of src/anthro/photo.py (S7a) and crop_pad_resize from src/anthro/preprocess.py (S9).
 *
 * What and why (same rules as Python, so the same photo is refused for the same reason in the same words):
 * - clean: keep the largest blob (4-connected, as scipy.ndimage.label), fill small enclosed holes, count
 *   person-sized blobs, keep soft edges only next to the body.
 * - check: one person, head and feet inside the frame, body tall enough, phone upright, side arms down.
 * - toBodym: crop head to heel, scale to 832 px tall (Pillow-exact bilinear), centre on 960 x 720, threshold at
 *   128 so the canvas is pure 0/255 like BodyM's masks (D-054).
 * - Numbers that Python keeps as float32 are rounded to float32 here (Math.fround), so edge pixels match.
 *
 * Challenges: Python's round() rounds halves to even; Pillow's resize is reproduced exactly (resample.js).
 */
import { resizeBilinear, roundHalfEven } from './resample.js';

export const CANVAS = [960, 720];
export const BODY_PX = 832;
export const MIN_BODY_PX = 600;
export const SMALL_HOLE = 0.005;
export const SECOND_PERSON = 0.15;
export const EDGE_PX = 2;
export const MAX_TILT_DEG = 5.0;
const MARGIN = 0.03;

export class PhotoError extends Error {}

/** 4-connected labelling in raster order (scipy.ndimage.label's default). Returns {labels, n, sizes}. */
export function label(mask, h, w) {
  const labels = new Int32Array(h * w);
  const sizes = [0];
  const stack = new Int32Array(h * w);
  let n = 0;
  for (let i = 0; i < h * w; i++) {
    if (!mask[i] || labels[i]) continue;
    n += 1;
    let top = 0, size = 0;
    stack[top++] = i;
    labels[i] = n;
    while (top) {
      const p = stack[--top];
      size++;
      const y = (p / w) | 0, x = p - y * w;
      if (y > 0 && mask[p - w] && !labels[p - w]) { labels[p - w] = n; stack[top++] = p - w; }
      if (y < h - 1 && mask[p + w] && !labels[p + w]) { labels[p + w] = n; stack[top++] = p + w; }
      if (x > 0 && mask[p - 1] && !labels[p - 1]) { labels[p - 1] = n; stack[top++] = p - 1; }
      if (x < w - 1 && mask[p + 1] && !labels[p + 1]) { labels[p + 1] = n; stack[top++] = p + 1; }
    }
    sizes.push(size);
  }
  return { labels, n, sizes };
}

function dilateCross(mask, h, w, iterations) {
  let cur = mask;
  for (let it = 0; it < iterations; it++) {
    const out = new Uint8Array(h * w);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const p = y * w + x;
        out[p] = cur[p] || (y > 0 && cur[p - w]) || (y < h - 1 && cur[p + w]) ||
          (x > 0 && cur[p - 1]) || (x < w - 1 && cur[p + 1]) ? 1 : 0;
      }
    }
    cur = out;
  }
  return cur;
}

/**
 * @param {Float32Array} prob person probability, h * w
 * @returns {{body: Uint8Array, soft: Float32Array, people: number}}
 */
export function clean(prob, h, w, threshold = 0.5) {
  const binary = new Uint8Array(h * w);
  for (let i = 0; i < h * w; i++) binary[i] = prob[i] >= threshold ? 1 : 0;
  const { labels, n, sizes } = label(binary, h, w);
  if (n === 0) return { body: binary, soft: new Float32Array(h * w), people: 0 };
  let biggest = 1;
  for (let i = 2; i <= n; i++) if (sizes[i] > sizes[biggest]) biggest = i;
  const max = sizes[biggest];
  let people = 0;
  for (let i = 1; i <= n; i++) if (sizes[i] >= SECOND_PERSON * max) people++;
  const body = new Uint8Array(h * w);
  let bodySum = 0;
  for (let i = 0; i < h * w; i++) if (labels[i] === biggest) { body[i] = 1; bodySum++; }
  const inv = new Uint8Array(h * w);
  for (let i = 0; i < h * w; i++) inv[i] = body[i] ? 0 : 1;
  const holes = label(inv, h, w);
  if (holes.n) {
    const border = new Set();
    for (let x = 0; x < w; x++) { border.add(holes.labels[x]); border.add(holes.labels[(h - 1) * w + x]); }
    for (let y = 0; y < h; y++) { border.add(holes.labels[y * w]); border.add(holes.labels[y * w + w - 1]); }
    const fill = new Uint8Array(holes.n + 1);
    for (let i = 1; i <= holes.n; i++) {
      if (!border.has(i) && holes.sizes[i] < SMALL_HOLE * bodySum) fill[i] = 1;
    }
    for (let i = 0; i < h * w; i++) if (fill[holes.labels[i]]) body[i] = 1;
  }
  const lowCap = Math.fround(threshold - 1e-3);
  const near = dilateCross(body, h, w, 2);
  const soft = new Float32Array(h * w);
  for (let i = 0; i < h * w; i++) {
    if (!near[i]) continue;
    soft[i] = body[i] ? Math.max(prob[i], threshold) : Math.min(prob[i], lowCap);
  }
  return { body, soft, people };
}

function rowsCols(body, h, w) {
  let top = -1, bottom = -1, left = w, right = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!body[y * w + x]) continue;
      if (top < 0) top = y;
      bottom = y;
      if (x < left) left = x;
      if (x > right) right = x;
    }
  }
  return { top, bottom, left, right };
}

export function armsAwayInSide(body, h, w, top, bottom) {
  const bh = bottom - top + 1;
  const y0 = top + Math.trunc(0.30 * bh), y1 = top + Math.trunc(0.50 * bh);
  let many = 0, rows = 0;
  for (let y = y0; y < y1; y++) {
    let runs = 0, prev = 0;
    for (let x = 0; x < w; x++) {
      const v = body[y * w + x];
      if (v && !prev) runs++;
      prev = v;
    }
    rows++;
    if (runs >= 2) many++;
  }
  return rows > 0 && many / rows > 0.6;
}

/** @returns {string[]} problems (empty = accepted) */
export function check(body, h, w, people, view, tilt = null) {
  const problems = [];
  const { top, bottom } = rowsCols(body, h, w);
  if (people === 0 || top < 0) {
    return ['no person found in the photo: stand in the middle of the frame, whole body visible'];
  }
  if (people > 1) {
    problems.push('more than one person in the photo: only the person being measured should be visible');
  }
  if (top <= EDGE_PX) problems.push('the head touches the top of the photo: step back or tilt the phone less');
  if (bottom >= h - 1 - EDGE_PX) {
    problems.push('the feet touch the bottom of the photo: the whole body, feet included, must show');
  }
  if (bottom - top + 1 < MIN_BODY_PX) {
    problems.push(`the body is only ${bottom - top + 1} pixels tall in the photo (needs ${MIN_BODY_PX}): ` +
      'come closer or use a higher-resolution photo');
  }
  if (tilt) {
    const { pitch, roll } = tilt;
    if (Math.max(Math.abs(pitch), Math.abs(roll)) > MAX_TILT_DEG) {
      problems.push(`the phone was tilted (${roundHalfEven(pitch)} deg forward, ${roundHalfEven(roll)} deg ` +
        `sideways): hold it upright (within ${MAX_TILT_DEG} deg)`);
    }
  }
  if (view === 'side' && armsAwayInSide(body, h, w, top, bottom)) {
    problems.push('in the side photo the arms are away from the body: let them hang by your sides');
  }
  return problems;
}

/** Which way a side silhouette faces, from the feet ('left' | 'right' | null). */
export function facing(body, h, w) {
  const { top, bottom } = rowsCols(body, h, w);
  if (top < 0) return null;
  let nRows = 0;
  for (let y = top; y <= bottom; y++) {
    for (let x = 0; x < w; x++) if (body[y * w + x]) { nRows++; break; }
  }
  if (nRows < 50) return null;
  const bh = bottom - top + 1;
  const centre = (a, b) => {
    let s = 0, c = 0;
    for (let y = top + Math.trunc(a * bh); y < Math.min(h, top + Math.trunc(b * bh)); y++) {
      for (let x = 0; x < w; x++) if (body[y * w + x]) { s += x; c++; }
    }
    return c ? s / c : null;
  };
  const ankle = centre(0.90, 0.95), foot = centre(0.97, 1.0);
  if (ankle === null || foot === null) return null;
  const shift = foot - ankle;
  let width = 0;
  for (let x = 0; x < w; x++) {
    for (let y = top + Math.trunc(0.97 * bh); y <= bottom; y++) if (body[y * w + x]) { width++; break; }
  }
  width = Math.max(1, width);
  if (Math.abs(shift) < 0.05 * width) return null;
  return shift > 0 ? 'right' : 'left';
}

/** Soft mask -> crisp 960 x 720 BodyM canvas (Uint8Array, 0/255). */
export function toBodym(soft, body, h, w) {
  const { top, bottom, left, right } = rowsCols(body, h, w);
  const ch = bottom - top + 1, cw = right - left + 1;
  const crop = new Uint8Array(ch * cw);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      crop[y * cw + x] = Math.floor(Math.fround(soft[(top + y) * w + left + x] * 255));
    }
  }
  const scale = BODY_PX / ch;
  const newW = Math.max(1, Math.trunc(roundHalfEven(cw * scale)));
  if (newW > CANVAS[1]) {
    throw new PhotoError('the body is too wide for its height: arms or legs are spread too far apart');
  }
  const im = resizeBilinear(crop, ch, cw, BODY_PX, newW);
  const canvas = new Uint8Array(CANVAS[0] * CANVAS[1]);
  const y0 = Math.floor((CANVAS[0] - BODY_PX) / 2), x0 = Math.floor((CANVAS[1] - newW) / 2);
  for (let y = 0; y < BODY_PX; y++) {
    for (let x = 0; x < newW; x++) canvas[(y0 + y) * CANVAS[1] + x0 + x] = im[y * newW + x] >= 128 ? 255 : 0;
  }
  return canvas;
}

function mirror(canvas, h, w) {
  const out = new Uint8Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = canvas[y * w + w - 1 - x];
  return out;
}

/**
 * Probability map -> silhouette, or PhotoError listing every problem (same wording as Python).
 * @returns {{mask: Uint8Array, facing: string|null, mirrored: boolean, notes: string[]}}
 */
export function silhouette(prob, h, w, view, bodymFacing = null, tilt = null) {
  const { body, soft, people } = clean(prob, h, w);
  const problems = check(body, h, w, people, view, tilt);
  if (problems.length) throw new PhotoError(`${view} photo: ` + problems.join('; '));
  const out = { mask: toBodym(soft, body, h, w), facing: null, mirrored: false, notes: [] };
  if (view === 'side') {
    out.facing = facing(body, h, w);
    if (bodymFacing && out.facing && out.facing !== bodymFacing) {
      out.mask = mirror(out.mask, CANVAS[0], CANVAS[1]);
      out.mirrored = true;
    } else if (bodymFacing && out.facing === null) {
      out.notes.push('side photo: direction could not be read from the feet; used as taken');
    }
  }
  return out;
}

/** preprocess.crop_pad_resize: body-centred, aspect-kept, (imgH, imgW) uint8 from a boolean mask. */
export function cropPadResize(mask, h, w, imgH, imgW) {
  let y0 = h, y1 = -1, x0 = w, x1 = -1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      if (y < y0) y0 = y;
      if (y > y1) y1 = y;
      if (x < x0) x0 = x;
      if (x > x1) x1 = x;
    }
  }
  if (y1 < 0) return new Uint8Array(imgH * imgW);
  y1 += 1; x1 += 1;
  const m = Math.trunc(MARGIN * (y1 - y0));
  y0 = Math.max(0, y0 - m); y1 = Math.min(h, y1 + m);
  x0 = Math.max(0, x0 - m); x1 = Math.min(w, x1 + m);
  let ch = y1 - y0, cw = x1 - x0;
  const target = imgH / imgW;
  let padT = 0, padL = 0, ph = ch, pw = cw;
  if (ch / cw > target) {
    const pad = Math.trunc(roundHalfEven(ch / target)) - cw;
    padL = Math.floor(pad / 2); pw = cw + pad;
  } else {
    const pad = Math.trunc(roundHalfEven(cw * target)) - ch;
    padT = Math.floor(pad / 2); ph = ch + pad;
  }
  const crop = new Uint8Array(ph * pw);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) crop[(y + padT) * pw + x + padL] = mask[(y0 + y) * w + x0 + x] ? 255 : 0;
  }
  return resizeBilinear(crop, ph, pw, imgH, imgW);
}

/** preprocess.load_mask on an in-memory canvas: True where > 127. */
export function toBool(u8) {
  const out = new Uint8Array(u8.length);
  for (let i = 0; i < u8.length; i++) out[i] = u8[i] > 127 ? 1 : 0;
  return out;
}
