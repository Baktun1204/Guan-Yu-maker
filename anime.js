// Drawn-character support. The photo models (MediaPipe) rarely recognise
// anime or cartoon art, so drawings get their own path:
//   - an anime face detector (YOLOv8, ONNX) finds the faces,
//   - a salient-object model (U2-Net, ONNX) cuts the character out,
//   - flat cel colours let us read skin, hair, mouth, jaw and clothes
//     directly from the pixels.

import { rgbToOklab, oklabToRgb, boxBlur, L_WEIGHT } from "./colour.js";
import { scratch, context } from "./canvas.js";

// onnxruntime-web 1.16: its single-threaded build needs no shared memory,
// which is what works reliably in Safari on iPhone.
const ORT_URL = new URL("./vendor/ort/", import.meta.url).href;
const FACE_MODEL = new URL("./models/anime_face.onnx", import.meta.url).href;
const SUBJECT_MODEL = new URL("./models/u2netp.onnx", import.meta.url).href;
const LANDMARK_MODEL = new URL("./models/anime_landmarks.onnx", import.meta.url).href;
const STYLE_MODEL = new URL("./models/anime_real.onnx", import.meta.url).href;
const FACE_THRESHOLD = 0.3;

let runtimePromise = null;
const sessions = {};

function runtime() {
  if (!runtimePromise) {
    runtimePromise = new Promise((resolve, reject) => {
      if (window.ort) return resolve(window.ort);
      const script = document.createElement("script");
      script.src = ORT_URL + "ort.min.js";
      script.onload = () => (window.ort ? resolve(window.ort) : reject(new Error("The drawing runtime did not start.")));
      script.onerror = () => reject(new Error("Could not load the drawing runtime."));
      document.head.appendChild(script);
    }).then((ort) => {
      ort.env.wasm.wasmPaths = ORT_URL;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      return ort;
    });
    runtimePromise.catch(() => { runtimePromise = null; });
  }
  return runtimePromise;
}

// Drops the loaded drawing models to give their memory back (phones).
export async function releaseDrawingModels() {
  for (const url of Object.keys(sessions)) {
    const pending = sessions[url];
    delete sessions[url];
    try { (await pending).release?.(); } catch { /* already gone */ }
  }
}

async function session(url) {
  const ort = await runtime();
  if (!sessions[url]) {
    sessions[url] = ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
    sessions[url].catch(() => { delete sessions[url]; });
  }
  return sessions[url];
}

function scaledPixels(canvas, width, height, drawW, drawH, fill) {
  const c = scratch("model-input-" + width, width, height);
  const ctx = context(c, { willReadFrequently: true });
  ctx.fillStyle = fill;
  ctx.fillRect(0, 0, width, height);
  ctx.drawImage(canvas, 0, 0, drawW, drawH);
  return ctx.getImageData(0, 0, width, height).data;
}

function iou(a, b) {
  const x0 = Math.max(a.cx - a.w / 2, b.cx - b.w / 2), x1 = Math.min(a.cx + a.w / 2, b.cx + b.w / 2);
  const y0 = Math.max(a.cy - a.h / 2, b.cy - b.h / 2), y1 = Math.min(a.cy + a.h / 2, b.cy + b.h / 2);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

// Probability (0..1) that the area around a face is a drawing rather than a
// photograph. Decides which of the two pipelines handles that face.
export async function drawnProbability(canvas, box) {
  const ort = await runtime();
  const model = await session(STYLE_MODEL);
  const SIZE = 384;
  const side = Math.max(box.w, box.h) * 2.4;
  const c = scratch("model-input-" + SIZE, SIZE, SIZE);
  const ctx = context(c, { willReadFrequently: true });
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(canvas, box.cx - side / 2, box.cy - side / 2, side, side, 0, 0, SIZE, SIZE);
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const input = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    for (let ch = 0; ch < 3; ch++) input[ch * plane + i] = (px[i * 4 + ch] / 255 - 0.5) / 0.5;
  }
  const result = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const out = result[model.outputNames[0]].data; // [anime, real]
  return out[0] / (out[0] + out[1] || 1);
}

// 24 facial landmarks for one drawn face, each {x, y, c} in canvas pixels
// with a confidence c. Order: 0 left cheek, 1 chin, 2 right cheek, 3-8
// eyebrows, 9 nose, 10-14 left eye (14 centre), 15-19 right eye (19 centre),
// 20-23 mouth (left corner, top, right corner, bottom).
async function landmarkPass(canvas, x0, y0, side, mirrored) {
  const ort = await runtime();
  const model = await session(LANDMARK_MODEL);
  const SIZE = 128;
  const c = scratch("model-input-" + SIZE, SIZE, SIZE);
  const ctx = context(c, { willReadFrequently: true });
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.imageSmoothingQuality = "high";
  if (mirrored) { ctx.translate(SIZE, 0); ctx.scale(-1, 1); }
  ctx.drawImage(canvas, x0, y0, side, side, 0, 0, SIZE, SIZE);
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const input = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    for (let ch = 0; ch < 3; ch++) input[ch * plane + i] = (px[i * 4 + ch] / 255 - 0.5) / 0.5;
  }
  const result = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const out = result[model.outputNames[0]];
  const hh = out.dims[2], hw = out.dims[3];
  const marks = [];
  for (let k = 0; k < 24; k++) {
    const map = out.data.subarray(k * hh * hw, (k + 1) * hh * hw);
    let best = 0;
    for (let i = 1; i < map.length; i++) if (map[i] > map[best]) best = i;
    const bx = best % hw, by = (best / hw) | 0;
    // Sub-cell position from the weighted centre of the peak's neighbourhood.
    let sum = 0, sx = 0, sy = 0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const x = bx + dx, y = by + dy;
        if (x < 0 || y < 0 || x >= hw || y >= hh) continue;
        const v = Math.max(0, map[y * hw + x]);
        sum += v; sx += v * x; sy += v * y;
      }
    }
    let fx = ((sum ? sx / sum : bx) + 0.5) / hw;
    const fy = ((sum ? sy / sum : by) + 0.5) / hh;
    if (mirrored) fx = 1 - fx;
    marks.push({ x: x0 + fx * side, y: y0 + fy * side, c: map[best] });
  }
  if (!mirrored) return marks;
  // A mirrored face swaps left and right landmarks.
  const SWAP = [2, 1, 0, 8, 7, 6, 5, 4, 3, 9, 17, 16, 15, 18, 19, 12, 11, 10, 13, 14, 22, 21, 20, 23];
  return SWAP.map((from) => marks[from]);
}

// 24 facial landmarks for one drawn face, each {x, y, c} in canvas pixels
// with a confidence c. Order: 0 left cheek, 1 chin, 2 right cheek, 3-8
// eyebrows, 9 nose, 10-14 left eye (14 centre), 15-19 right eye (19 centre),
// 20-23 mouth (left corner, top, right corner, bottom).
//
// The model is run three ways (as is, mirrored, and zoomed out). A point
// only keeps its confidence when at least two runs agree on where it is,
// which filters out the confident-but-wrong answers the model gives on art
// styles it was not trained on.
export async function faceLandmarks(canvas, box) {
  const base = Math.max(box.w, box.h);
  const frame = (scale) => {
    const side = base * scale;
    return [box.cx - side / 2, box.cy - side / 2 - side * 0.06, side];
  };
  const runs = [
    await landmarkPass(canvas, ...frame(1.25), false),
    await landmarkPass(canvas, ...frame(1.25), true),
    await landmarkPass(canvas, ...frame(1.5), false),
  ];
  const tolerance = base * 0.09;
  const marks = [];
  for (let k = 0; k < 24; k++) {
    const seen = runs.map((r) => r[k]).filter((p) => p.c > 0.3);
    let best = null;
    for (const p of seen) {
      const group = seen.filter((q) => Math.hypot(p.x - q.x, p.y - q.y) < tolerance);
      if (!best || group.length > best.length) best = group;
    }
    if (best && best.length >= 2) {
      const n = best.length;
      marks.push({
        x: best.reduce((s, p) => s + p.x, 0) / n,
        y: best.reduce((s, p) => s + p.y, 0) / n,
        c: best.reduce((s, p) => s + p.c, 0) / n,
      });
    } else {
      marks.push({ ...runs[0][k], c: Math.min(runs[0][k].c, 0.2) });
    }
  }
  return marks;
}

// Returns face boxes {cx, cy, w, h, score} in canvas pixels.
export async function detectAnimeFaces(canvas) {
  const ort = await runtime();
  const model = await session(FACE_MODEL);
  const SIZE = 640;
  const scale = SIZE / Math.max(canvas.width, canvas.height);
  const dw = Math.round(canvas.width * scale), dh = Math.round(canvas.height * scale);
  const px = scaledPixels(canvas, SIZE, SIZE, dw, dh, "rgb(114,114,114)");
  const plane = SIZE * SIZE;
  const input = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    input[i] = px[i * 4] / 255;
    input[plane + i] = px[i * 4 + 1] / 255;
    input[2 * plane + i] = px[i * 4 + 2] / 255;
  }
  const result = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const out = result[model.outputNames[0]];
  const anchors = out.dims[2];
  const d = out.data;
  const boxes = [];
  for (let i = 0; i < anchors; i++) {
    const score = d[4 * anchors + i];
    if (score < FACE_THRESHOLD) continue;
    boxes.push({
      cx: d[i] / scale, cy: d[anchors + i] / scale,
      w: d[2 * anchors + i] / scale, h: d[3 * anchors + i] / scale, score,
    });
  }
  boxes.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const box of boxes) if (kept.every((k) => iou(k, box) < 0.45)) kept.push(box);
  return kept;
}

// Runs the salient-object model on one rectangle of the canvas and merges
// the result into `mask` (keeping the stronger value).
async function saliency(canvas, mask, rect) {
  const ort = await runtime();
  const model = await session(SUBJECT_MODEL);
  const SIZE = 320;
  const c = scratch("model-input-" + SIZE, SIZE, SIZE);
  const ctx = context(c, { willReadFrequently: true });
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(canvas, rect.x, rect.y, rect.w, rect.h, 0, 0, SIZE, SIZE);
  const px = ctx.getImageData(0, 0, SIZE, SIZE).data;
  const plane = SIZE * SIZE;
  const input = new Float32Array(plane * 3);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < plane; i++) {
    for (let ch = 0; ch < 3; ch++) input[ch * plane + i] = (px[i * 4 + ch] / 255 - mean[ch]) / std[ch];
  }
  const result = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const small = result[model.outputNames[0]].data;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < plane; i++) { if (small[i] < lo) lo = small[i]; if (small[i] > hi) hi = small[i]; }
  const range = hi - lo || 1;

  const w = canvas.width;
  for (let y = rect.y; y < rect.y + rect.h; y++) {
    const fy = Math.min(SIZE - 1.001, ((y - rect.y + 0.5) * SIZE) / rect.h - 0.5);
    const y0 = Math.max(0, Math.floor(fy)), ty = Math.max(0, fy - y0);
    for (let x = rect.x; x < rect.x + rect.w; x++) {
      const fx = Math.min(SIZE - 1.001, ((x - rect.x + 0.5) * SIZE) / rect.w - 0.5);
      const x0 = Math.max(0, Math.floor(fx)), tx = Math.max(0, fx - x0);
      const i = y0 * SIZE + x0;
      const top = small[i] + (small[i + 1] - small[i]) * tx;
      const bottom = small[i + SIZE] + (small[i + SIZE + 1] - small[i + SIZE]) * tx;
      const v = (top + (bottom - top) * ty - lo) / range;
      if (v > mask[y * w + x]) mask[y * w + x] = v;
    }
  }
}

// Many drawings sit on a plain backdrop. When the border of the picture is
// one or two flat colours, everything that is not those colours is a
// character, which is more dependable than the saliency model for groups.
function addFlatBackgroundCutout(mask, pixels, lab, w, h) {
  const band = Math.max(2, Math.round(Math.min(w, h) * 0.02));
  const border = [];
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      if (x < band || y < band || x >= w - band || y >= h - band) border.push(y * w + x);
    }
  }
  const colours = dominantColours(pixels, lab, (fn) => border.forEach(fn), 2);
  if (!colours.length) return;
  const isBackdrop = (i) => colours.some((c) => labDistance(lab, i, c) < 0.035);
  let covered = 0;
  for (const i of border) if (isBackdrop(i)) covered++;
  if (covered < border.length * 0.8) return; // not a plain backdrop
  for (let i = 0; i < mask.length; i++) if (!isBackdrop(i)) mask[i] = 1;
}

// Soft 0..1 mask of the characters, at canvas resolution. With several
// characters each one is also cut out on its own, close up, because the
// model only keeps the most prominent subject of whatever it is shown.
export async function subjectMask(canvas, boxes = [], pixels = null, lab = null) {
  const w = canvas.width, h = canvas.height;
  const mask = new Float32Array(w * h);
  await saliency(canvas, mask, { x: 0, y: 0, w, h });
  if (pixels && lab) addFlatBackgroundCutout(mask, pixels, lab, w, h);
  if (boxes.length > 1) {
    for (const box of boxes) {
      const x0 = Math.max(0, Math.round(box.cx - box.w * 1.7)), x1 = Math.min(w, Math.round(box.cx + box.w * 1.7));
      const y0 = Math.max(0, Math.round(box.cy - box.h * 1.3)), y1 = Math.min(h, Math.round(box.cy + box.h * 6));
      if (x1 - x0 > 16 && y1 - y0 > 16) await saliency(canvas, mask, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    }
  }
  return mask;
}

// Whole-image OKLab with lightness pre-weighted, so plain Euclidean distance
// compares "is this the same paint" rather than "is this the same shade".
export function weightedLab(pixels, count) {
  const out = new Float32Array(count * 3);
  const lab = new Float32Array(3);
  for (let i = 0; i < count; i++) {
    rgbToOklab(pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], lab);
    out[i * 3] = lab[0] * L_WEIGHT;
    out[i * 3 + 1] = lab[1];
    out[i * 3 + 2] = lab[2];
  }
  return out;
}

function labDistance(lab, i, c) {
  const d0 = lab[i * 3] - c[0], d1 = lab[i * 3 + 1] - c[1], d2 = lab[i * 3 + 2] - c[2];
  return Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
}

// Most common colours among the pixels picked by `visit`, as weighted Lab.
function dominantColours(pixels, lab, visit, howMany) {
  const counts = new Map();
  visit((i) => {
    const key = ((pixels[i * 4] >> 3) << 10) | ((pixels[i * 4 + 1] >> 3) << 5) | (pixels[i * 4 + 2] >> 3);
    let entry = counts.get(key);
    if (!entry) counts.set(key, (entry = [0, 0, 0, 0]));
    entry[0]++;
    entry[1] += lab[i * 3];
    entry[2] += lab[i * 3 + 1];
    entry[3] += lab[i * 3 + 2];
  });
  const ranked = [...counts.values()].sort((a, b) => b[0] - a[0]);
  const picked = [];
  for (const e of ranked) {
    const colour = [e[1] / e[0], e[2] / e[0], e[3] / e[0]];
    if (picked.length && e[0] < picked[0].count * 0.25) break;
    if (picked.every((p) => Math.hypot(p.colour[0] - colour[0], p.colour[1] - colour[1], p.colour[2] - colour[2]) > 0.05)) {
      picked.push({ colour, count: e[0] });
      if (picked.length === howMany) break;
    }
  }
  return picked.map((p) => p.colour);
}

const median = (values) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[sorted.length >> 1];
};

function cssFromLab(L, a, b) {
  const rgb = [0, 0, 0];
  oklabToRgb(Math.max(0, Math.min(1, L)), a, b, rgb);
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

// Read one drawn face: skin and hair colours, the outline of the lower
// face, the mouth, and the geometry the beard renderer needs.
export function analyseFace(pixels, lab, w, h, subject, box, others = [], marks = null, mesh = null) {
  const { cx, cy, w: bw, h: bh } = box;
  const clampX = (x) => Math.max(0, Math.min(w - 1, Math.round(x)));
  const clampY = (y) => Math.max(0, Math.min(h - 1, Math.round(y)));
  const region = (x0, x1, y0, y1) => (fn) => {
    const ax = clampX(x0), bx = clampX(x1), ay = clampY(y0), by = clampY(y1);
    for (let y = ay; y <= by; y++) for (let x = ax; x <= bx; x++) fn(y * w + x, x, y);
  };

  // Skin: the most common colour across the cheeks and nose.
  const cheeks = region(cx - bw * 0.3, cx + bw * 0.3, cy + bh * 0.08, cy + bh * 0.36);
  const skin = dominantColours(pixels, lab, (fn) => cheeks(fn), 1)[0];
  if (!skin) return null;
  const SKIN_NEAR = 0.05;

  // The connected patch of skin that makes up the face.
  // (Kept close to this face's box, and out of any neighbouring face.)
  const rx0 = clampX(cx - bw * 0.62), rx1 = clampX(cx + bw * 0.62);
  const ry0 = clampY(cy - bh * 0.55), ry1 = clampY(cy + bh * 0.85);
  const inNeighbour = (x, y) => {
    if (Math.abs(x - cx) < bw * 0.3 && Math.abs(y - cy) < bh * 0.3) return false;
    return others.some((o) => Math.abs(x - o.cx) < o.w * 0.42 && Math.abs(y - o.cy) < o.h * 0.42);
  };
  const rw = rx1 - rx0 + 1, rh = ry1 - ry0 + 1;
  const patch = new Uint8Array(rw * rh);
  const stack = [];
  cheeks((i, x, y) => {
    if (labDistance(lab, i, skin) < SKIN_NEAR) {
      const k = (y - ry0) * rw + (x - rx0);
      if (!patch[k]) { patch[k] = 1; stack.push(k); }
    }
  });
  if (stack.length < 12) return null;
  while (stack.length) {
    const k = stack.pop();
    const x = k % rw, y = (k / rw) | 0;
    const visit = (nx, ny) => {
      if (nx < 0 || ny < 0 || nx >= rw || ny >= rh) return;
      const nk = ny * rw + nx;
      if (patch[nk] || labDistance(lab, (ny + ry0) * w + nx + rx0, skin) >= SKIN_NEAR) return;
      if (inNeighbour(nx + rx0, ny + ry0)) return;
      patch[nk] = 1;
      stack.push(nk);
    };
    visit(x + 1, y); visit(x - 1, y); visit(x, y + 1); visit(x, y - 1);
  }
  const inPatch = (x, y) => x >= rx0 && x <= rx1 && y >= ry0 && y <= ry1 && patch[(y - ry0) * rw + (x - rx0)] === 1;
  const rowExtent = (y) => {
    let left = -1, right = -1;
    for (let x = rx0; x <= rx1; x++) {
      if (inPatch(x, y)) { if (left < 0) left = x; right = x; }
    }
    return left < 0 ? null : { left, right };
  };

  // Chin: where the skin stops below the middle of the face. If the neck is
  // painted in the same colour with no line, fall back to proportions.
  const limit = clampY(cy + bh * 0.72);
  const bottoms = [];
  for (let x = clampX(cx - bw * 0.1); x <= clampX(cx + bw * 0.1); x++) {
    let y = clampY(cy + bh * 0.25);
    if (!inPatch(x, y)) continue;
    while (y < limit && inPatch(x, y + 1)) y++;
    bottoms.push(y);
  }
  let chinY = bottoms.length ? median(bottoms) : cy + bh * 0.47;
  if (chinY >= limit - 1) {
    // Neck and face share one colour: the chin is where the narrowing face
    // reaches the width of the neck.
    chinY = cy + bh * 0.47;
    const widths = [];
    for (let y = clampY(cy + bh * 0.25); y <= limit; y++) {
      const extent = rowExtent(y);
      widths.push(extent ? extent.right - extent.left : Infinity);
    }
    const neck = Math.min(...widths);
    const at = widths.findIndex((width) => width <= neck * 1.3);
    if (Number.isFinite(neck) && at >= 0) chinY = Math.min(cy + bh * 0.6, clampY(cy + bh * 0.25) + at);
  }
  chinY = Math.max(chinY, cy + bh * 0.3);
  const chinRow = rowExtent(clampY(chinY - bh * 0.02));
  let chinX = chinRow ? (chinRow.left + chinRow.right) / 2 : cx;
  chinX = Math.max(cx - bw * 0.2, Math.min(cx + bw * 0.2, chinX));

  // Jaw: the actual edge of the skin on each side, from cheek level to chin.
  const jawTop = cy + (chinY - cy) * 0.42;
  const leftSide = [], rightSide = [];
  const ROWS = 9;
  for (let k = 0; k < ROWS; k++) {
    const y = clampY(jawTop + ((chinY - jawTop) * k) / ROWS);
    const extent = rowExtent(y);
    if (!extent) continue;
    leftSide.push({ x: extent.left, y });
    rightSide.push({ x: extent.right, y });
  }
  if (leftSide.length < 3) return null;
  for (let k = 1; k < leftSide.length; k++) {
    leftSide[k].x = Math.max(leftSide[k].x, leftSide[k - 1].x);
    rightSide[k].x = Math.min(rightSide[k].x, rightSide[k - 1].x);
  }
  let chin = { x: chinX, y: chinY };
  let jaw = [...leftSide, chin, ...rightSide.reverse()];
  let faceW = Math.max(bw * 0.55, jaw[jaw.length - 1].x - jaw[0].x);

  // Mouth: the largest non-skin blob enclosed in the lower face.
  const mx0 = clampX(chinX - bw * 0.22), mx1 = clampX(chinX + bw * 0.22);
  const my0 = clampY(cy + bh * 0.12), my1 = clampY(chinY - bh * 0.03);
  const mw = mx1 - mx0 + 1, mh = Math.max(0, my1 - my0 + 1);
  const holes = new Uint8Array(mw * mh);
  const margin = bw * 0.04;
  for (let y = my0; y <= my1; y++) {
    const extent = rowExtent(y);
    if (!extent) continue;
    for (let x = mx0; x <= mx1; x++) {
      if (x < extent.left + margin || x > extent.right - margin) continue;
      if (!inPatch(x, y) && labDistance(lab, y * w + x, skin) > 0.08) holes[(y - my0) * mw + (x - mx0)] = 1;
    }
  }
  let mouth = null;
  for (let start = 0; start < holes.length; start++) {
    if (holes[start] !== 1) continue;
    let area = 0, sumX = 0, minX = Infinity, maxX = -1, minY = Infinity, maxY = -1;
    const queue = [start];
    holes[start] = 2;
    while (queue.length) {
      const k = queue.pop();
      const x = k % mw, y = (k / mw) | 0;
      area++; sumX += x;
      if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y;
      for (const [nx, ny] of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]) {
        if (nx < 0 || ny < 0 || nx >= mw || ny >= mh) continue;
        const nk = ny * mw + nx;
        if (holes[nk] === 1) { holes[nk] = 2; queue.push(nk); }
      }
    }
    // Prefer big blobs low on the face (the nose is small and higher up).
    const score = area * (0.5 + maxY / Math.max(1, mh));
    if (area >= Math.max(6, bw * bw * 0.0004) && (!mouth || score > mouth.score)) {
      mouth = { score, x: mx0 + sumX / area, top: my0 + minY, bottom: my0 + maxY, width: maxX - minX + 1 };
    }
  }
  if (!mouth) {
    const y = cy + (chinY - cy) * 0.64;
    mouth = { x: chinX, top: y - bh * 0.012, bottom: y + bh * 0.012, width: bw * 0.14 };
  }
  mouth.bottom = Math.min(mouth.bottom, chinY - bh * 0.03);
  mouth.top = Math.min(mouth.top, mouth.bottom - 1);
  const halfMouth = Math.max(bw * 0.07, Math.min(bw * 0.2, mouth.width / 2));

  // Head tilt, from where the chin sits relative to the middle of the face.
  const tilt = Math.max(-0.3, Math.min(0.3, Math.atan2(chinX - cx, chinY - cy) * 0.5));
  let down = { x: Math.sin(tilt), y: Math.cos(tilt) };
  let right = { x: down.y, y: -down.x };
  let noseBase = { x: mouth.x - down.x * bh * 0.09, y: mouth.top - bh * 0.09 };
  let lipTop = { x: mouth.x, y: mouth.top - bh * 0.012 };
  let lipBottom = { x: mouth.x, y: mouth.bottom };
  let mouthL = { x: mouth.x - halfMouth, y: (mouth.top + mouth.bottom) / 2 };
  let mouthR = { x: mouth.x + halfMouth, y: (mouth.top + mouth.bottom) / 2 };

  // Landmarks from the neural model replace the colour-based estimates
  // wherever the model is confident and the result is anatomically sane.
  let mouthFound = false, chinFound = false;
  if (marks) {
    const sure = (...ids) => ids.every((i) => marks[i].c > 0.4);
    const mid = (p, q) => ({ x: (p.x + q.x) / 2, y: (p.y + q.y) / 2 });
    const gap = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
    const alongAxis = (p, origin, axis) => (p.x - origin.x) * axis.x + (p.y - origin.y) * axis.y;
    let eyeMid = null, eyeGap = bw * 0.45;
    if (sure(14, 19) && marks[19].x - marks[14].x > bw * 0.15) {
      eyeGap = gap(marks[14], marks[19]);
      right = { x: (marks[19].x - marks[14].x) / eyeGap, y: (marks[19].y - marks[14].y) / eyeGap };
      down = { x: -right.y, y: right.x };
      eyeMid = mid(marks[14], marks[19]);
    }
    const origin = eyeMid || { x: cx, y: cy - bh * 0.05 };
    if (sure(20, 21, 22, 23)) {
      const centre = mid(marks[20], marks[22]);
      const drop = alongAxis(centre, origin, down), side = alongAxis(centre, origin, right);
      if (drop > eyeGap * 0.4 && drop < eyeGap * 2.4 && Math.abs(side) < eyeGap * 0.6) {
        mouthFound = true;
        const half = Math.max(bw * 0.06, gap(marks[20], marks[22]) / 2);
        mouthL = { x: centre.x - right.x * half, y: centre.y - right.y * half };
        mouthR = { x: centre.x + right.x * half, y: centre.y + right.y * half };
        lipTop = { x: marks[21].x - down.x * bh * 0.012, y: marks[21].y - down.y * bh * 0.012 };
        lipBottom = { ...marks[23] };
        const noseOk = sure(9) && alongAxis(marks[9], lipTop, down) < -bh * 0.02;
        noseBase = noseOk
          ? { x: marks[9].x + (lipTop.x - marks[9].x) * 0.4, y: marks[9].y + (lipTop.y - marks[9].y) * 0.4 }
          : { x: lipTop.x - down.x * bh * 0.08, y: lipTop.y - down.y * bh * 0.08 };
      }
    }
    if (!mouthFound && eyeMid) {
      // No trustworthy mouth: if the colour-based guess is also off, place
      // the mouth by proportion between the eyes and the chin.
      const centre = mid(mouthL, mouthR);
      const drop = alongAxis(centre, origin, down), side = alongAxis(centre, origin, right);
      if (!(drop > eyeGap * 0.4 && drop < eyeGap * 2.4 && Math.abs(side) < eyeGap * 0.6)) {
        const chinGuess = sure(1) && alongAxis(marks[1], origin, down) > eyeGap * 0.8 ? marks[1] : { x: origin.x + down.x * bh * 0.48, y: origin.y + down.y * bh * 0.48 };
        const m = { x: origin.x + (chinGuess.x - origin.x) * 0.7, y: origin.y + (chinGuess.y - origin.y) * 0.7 };
        const half = bw * 0.08;
        mouthL = { x: m.x - right.x * half, y: m.y - right.y * half };
        mouthR = { x: m.x + right.x * half, y: m.y + right.y * half };
        lipTop = { x: m.x - down.x * bh * 0.02, y: m.y - down.y * bh * 0.02 };
        lipBottom = { x: m.x + down.x * bh * 0.02, y: m.y + down.y * bh * 0.02 };
        noseBase = { x: m.x - down.x * bh * 0.1, y: m.y - down.y * bh * 0.1 };
        mouthFound = true;
      }
    }
    if (sure(1)) {
      const below = alongAxis(marks[1], lipBottom, down);
      if (below > bh * 0.02 && below < bh * 0.5 && Math.abs(alongAxis(marks[1], lipBottom, right)) < bw * 0.3) {
        chin = { x: marks[1].x, y: marks[1].y };
        chinFound = true;
        // If the mouth itself was not found, keep it a sensible way above the chin.
        if (!mouthFound && alongAxis(chin, lipBottom, down) < bh * 0.04) {
          const lift = bh * 0.14;
          for (const p of [mouthL, mouthR, lipTop, lipBottom, noseBase]) { p.x = p.x - mouth.x + chin.x - down.x * lift; p.y = p.y - mouth.bottom + chin.y - down.y * lift; }
        }
        // Jaw: a rounded V from cheek to chin to cheek.
        const cheekL = sure(0) && alongAxis(marks[0], chin, right) < -bw * 0.12
          ? marks[0] : { x: chin.x - right.x * bw * 0.36 - down.x * bh * 0.3, y: chin.y - right.y * bw * 0.36 - down.y * bh * 0.3 };
        const cheekR = sure(2) && alongAxis(marks[2], chin, right) > bw * 0.12
          ? marks[2] : { x: chin.x + right.x * bw * 0.36 - down.x * bh * 0.3, y: chin.y + right.y * bw * 0.36 - down.y * bh * 0.3 };
        const curve = (cheek) => {
          const dDown = alongAxis(chin, cheek, down), dRight = alongAxis(chin, cheek, right);
          const ctrl = { x: cheek.x + down.x * dDown * 0.8 + right.x * dRight * 0.22, y: cheek.y + down.y * dDown * 0.8 + right.y * dRight * 0.22 };
          const pts = [];
          for (let k = 0; k < 9; k++) {
            const t = k / 9, v = 1 - t;
            pts.push({ x: v * v * cheek.x + 2 * v * t * ctrl.x + t * t * chin.x, y: v * v * cheek.y + 2 * v * t * ctrl.y + t * t * chin.y });
          }
          return pts;
        };
        jaw = [...curve(cheekL), chin, ...curve(cheekR).reverse()];
        faceW = Math.max(bw * 0.55, gap(cheekL, cheekR));
      }
    }
  }

  // Semi-realistic art: the photo mesh model sometimes reads the face when
  // the anime landmark model cannot. Use it if it agrees with the face box.
  if (!(mouthFound && chinFound) && mesh) {
    const inBox = Math.abs(mesh.chin.x - cx) < bw * 0.35 && mesh.chin.y > cy + bh * 0.15 && mesh.chin.y < cy + bh * 0.75;
    if (inBox && mesh.faceW > bw * 0.45 && mesh.faceW < bw * 1.4) {
      ({ right, down, chin, jaw, faceW, noseBase, lipTop, lipBottom, mouthL, mouthR } = mesh);
      mouthFound = chinFound = true;
    }
  }

  // Last line of defence for styles nothing recognises: the face box itself
  // is reliable, so anything that strays outside it is replaced by typical
  // proportions.
  const plausible = (p, x0, x1, y0, y1) => p.x > cx + bw * x0 && p.x < cx + bw * x1 && p.y > cy + bh * y0 && p.y < cy + bh * y1;
  if (!plausible(chin, -0.3, 0.3, 0.22, 0.75)) {
    chin = { x: cx, y: cy + bh * 0.47 };
    jaw = [];
    for (let k = 0; k <= 16; k++) {
      const angle = (Math.PI * k) / 16;
      jaw.push({ x: cx - bw * 0.4 * Math.cos(angle), y: cy + bh * (0.15 + 0.32 * Math.sin(angle)) });
    }
    faceW = bw * 0.8;
  }
  const mouthMid = { x: (mouthL.x + mouthR.x) / 2, y: (mouthL.y + mouthR.y) / 2 };
  if (!plausible(mouthMid, -0.3, 0.3, 0.05, 0.6) || mouthMid.y > chin.y - bh * 0.03) {
    const m = { x: chin.x, y: chin.y - bh * 0.17 };
    mouthL = { x: m.x - bw * 0.08, y: m.y };
    mouthR = { x: m.x + bw * 0.08, y: m.y };
    lipTop = { x: m.x, y: m.y - bh * 0.02 };
    lipBottom = { x: m.x, y: m.y + bh * 0.02 };
    noseBase = { x: m.x, y: m.y - bh * 0.1 };
  }

  // Pull the jaw onto the real edge of the face where the skin colour makes
  // that edge visible, and read the drawing's ink line there (its width and
  // colour, or its absence in line-less art) so the beard is inked to match.
  const skinL = skin[0] / L_WEIGHT;
  const faceMid = { x: (jaw[0].x + jaw[jaw.length - 1].x) / 2, y: (jaw[0].y + jaw[jaw.length - 1].y) / 2 - bh * 0.1 };
  const inkWidths = [];
  const inkLab = [0, 0, 0];
  let inkCount = 0;
  const reach = Math.max(3, Math.round(bw * 0.08));
  const skinAt = (x, y) => x >= 0 && y >= 0 && x < w && y < h && labDistance(lab, Math.round(y) * w + Math.round(x), skin) < 0.06;
  const snapped = jaw.map((p, index) => {
    let nx = p.x - faceMid.x, ny = p.y - faceMid.y;
    const nl = Math.hypot(nx, ny) || 1;
    nx /= nl; ny /= nl;
    // Nearest place along the outward direction where skin gives way.
    let edge = null;
    for (let t = -reach; t < reach; t++) {
      if (skinAt(p.x + nx * t, p.y + ny * t) && skinAt(p.x + nx * (t - 1), p.y + ny * (t - 1)) && !skinAt(p.x + nx * (t + 1), p.y + ny * (t + 1))) {
        if (edge === null || Math.abs(t) < Math.abs(edge)) edge = t;
      }
    }
    if (edge === null) return p;
    // Dark pixels just past the edge are the outline.
    let run = 0;
    while (run < reach) {
      const x = Math.round(p.x + nx * (edge + 1 + run)), y = Math.round(p.y + ny * (edge + 1 + run));
      if (x < 0 || y < 0 || x >= w || y >= h) break;
      const i = y * w + x;
      if (lab[i * 3] / L_WEIGHT > Math.min(0.5, skinL - 0.25)) break;
      inkLab[0] += lab[i * 3]; inkLab[1] += lab[i * 3 + 1]; inkLab[2] += lab[i * 3 + 2];
      inkCount++;
      run++;
    }
    if (index > 2 && index < jaw.length - 3) inkWidths.push(run >= reach ? -1 : run);
    return { x: p.x + nx * edge, y: p.y + ny * edge };
  });
  // Smooth the snapped jaw so single stray points do not dent the beard.
  jaw = snapped.map((p, i) => {
    const a0 = snapped[Math.max(0, i - 1)], b0 = snapped[Math.min(snapped.length - 1, i + 1)];
    return { x: (a0.x + 2 * p.x + b0.x) / 4, y: (a0.y + 2 * p.y + b0.y) / 4 };
  });
  chin = jaw[jaw.length >> 1];
  const measured = inkWidths.filter((v) => v >= 0);
  const outlined = measured.filter((v) => v > 0);
  // Mostly no dark run past the skin edge means the art has no outlines.
  let inkWidth = null, inkColour = null;
  if (measured.length >= 4) {
    inkWidth = outlined.length >= measured.length * 0.5 ? median(outlined) : 0;
    if (inkWidth && inkCount) inkColour = cssFromLab(inkLab[0] / inkCount / L_WEIGHT, inkLab[1] / inkCount, inkLab[2] / inkCount);
  }
  chinY = chin.y;
  chinX = chin.x;

  // Hair: most common non-skin colour of the character above the eyes.
  // (A narrow window, so a neighbour's hair or ribbons are not mistaken for it.)
  const above = region(cx - bw * 0.5, cx + bw * 0.5, cy - bh * 0.9, cy - bh * 0.15);
  const hair = dominantColours(pixels, lab, (fn) => above((i) => {
    if (subject[i] > 0.5 && labDistance(lab, i, skin) > 0.08) fn(i);
  }), 3);

  // Beard paint: the hair colour pushed towards black, with a lighter tone
  // for highlights and a darker one for the ink line.
  let tone = null;
  if (hair.length) {
    const hairL = hair[0][0] / L_WEIGHT;
    const baseL = Math.max(0.13, Math.min(0.3, hairL * 0.55));
    const keep = 0.7 * Math.min(1, baseL / Math.max(0.05, hairL));
    const a = hair[0][1] * keep, b = hair[0][2] * keep;
    tone = {
      base: cssFromLab(baseL, a, b),
      light: cssFromLab(baseL + 0.2, a * 1.25, b * 1.25),
      line: inkColour || cssFromLab(baseL * 0.4, a * 0.4, b * 0.4),
      // Strand lines inside a near-black beard would vanish in ink, so they
      // are drawn a step lighter than the fill instead.
      strand: cssFromLab(baseL + 0.11, a * 1.1, b * 1.1),
    };
  }

  // Do not let the beard run past the character's feet.
  let figureBottom = chinY;
  for (let x = clampX(chinX - bw * 0.3); x <= clampX(chinX + bw * 0.3); x += 2) {
    for (let y = h - 1; y > figureBottom; y--) {
      if (subject[y * w + x] > 0.5) { figureBottom = y; break; }
    }
  }
  const faceH = bh * 0.85;
  let beardLength = faceH * 1.7;
  if (figureBottom < h - 4) beardLength = Math.min(beardLength, Math.max(bh * 0.45, (figureBottom - chinY) * 0.5));

  return {
    anime: true,
    right, down, faceW, faceH, chin, jaw, beardLength, tone,
    lineWidth: inkWidth === null ? Math.max(1.2, bw * 0.011) : inkWidth,
    noseBase, lipTop, lipBottom, mouthL, mouthR,
    skin, hair,
    bounds: { x0: cx - bw * 0.5, x1: cx + bw * 0.5, y0: cy - bh * 0.5, y1: chinY, clothesFrom: cy + bh * 0.15 },
  };
}

// Clothes on a drawing: whatever belongs to the character that is not a
// face, not this character's skin and not this character's hair.
export function clothesAlpha(lab, w, h, subject, face, allFaces) {
  const alpha = new Float32Array(w * h);
  // Clothes sit below the face; this keeps hair ornaments and hats out.
  for (let y = Math.max(0, Math.floor(face.bounds.clothesFrom)); y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (subject[i] <= 0.5) continue;
      if (labDistance(lab, i, face.skin) < 0.03) continue;
      let keep = true;
      for (const hair of face.hair) {
        if (labDistance(lab, i, hair) < 0.055) { keep = false; break; }
      }
      for (const other of allFaces) {
        const b = other.bounds;
        if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) { keep = false; break; }
      }
      if (keep) alpha[i] = 1;
    }
  }
  return boxBlur(alpha, w, h, 1);
}
