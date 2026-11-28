// Drawn-character support. The photo models (MediaPipe) rarely recognise
// anime or cartoon art, so drawings get their own path:
//   - an anime face detector (YOLOv8, ONNX) finds the faces,
//   - a salient-object model (U2-Net, ONNX) cuts the character out,
//   - flat cel colours let us read skin, hair, mouth, jaw and clothes
//     directly from the pixels.

import { rgbToOklab, oklabToRgb, boxBlur, L_WEIGHT } from "./colour.js";

const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
const FACE_MODEL = new URL("./models/anime_face.onnx", import.meta.url).href;
const SUBJECT_MODEL = new URL("./models/u2netp.onnx", import.meta.url).href;
const FACE_THRESHOLD = 0.3;

let runtimePromise = null;
const sessions = {};

function runtime() {
  if (!runtimePromise) {
    runtimePromise = import(ORT_URL + "ort.min.mjs").then((ort) => {
      ort.env.wasm.wasmPaths = ORT_URL;
      ort.env.wasm.numThreads = 1;
      return ort;
    });
    runtimePromise.catch(() => { runtimePromise = null; });
  }
  return runtimePromise;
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
  const c = document.createElement("canvas");
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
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

// Soft 0..1 mask of the main subject, at canvas resolution.
export async function subjectMask(canvas) {
  const ort = await runtime();
  const model = await session(SUBJECT_MODEL);
  const SIZE = 320;
  const px = scaledPixels(canvas, SIZE, SIZE, SIZE, SIZE, "#fff");
  const plane = SIZE * SIZE;
  const input = new Float32Array(plane * 3);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) input[c * plane + i] = (px[i * 4 + c] / 255 - mean[c]) / std[c];
  }
  const result = await model.run({ [model.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIZE, SIZE]) });
  const small = result[model.outputNames[0]].data;
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < plane; i++) { if (small[i] < lo) lo = small[i]; if (small[i] > hi) hi = small[i]; }
  const range = hi - lo || 1;

  const w = canvas.width, h = canvas.height;
  const mask = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const fy = Math.min(SIZE - 1.001, ((y + 0.5) * SIZE) / h - 0.5);
    const y0 = Math.max(0, Math.floor(fy)), ty = Math.max(0, fy - y0);
    for (let x = 0; x < w; x++) {
      const fx = Math.min(SIZE - 1.001, ((x + 0.5) * SIZE) / w - 0.5);
      const x0 = Math.max(0, Math.floor(fx)), tx = Math.max(0, fx - x0);
      const i = y0 * SIZE + x0;
      const top = small[i] + (small[i + 1] - small[i]) * tx;
      const bottom = small[i + SIZE] + (small[i + SIZE + 1] - small[i + SIZE]) * tx;
      mask[y * w + x] = (top + (bottom - top) * ty - lo) / range;
    }
  }
  return mask;
}

// How much of a region is perfectly flat colour. Cel-shaded drawings score
// high, photographs (skin texture, sensor noise) score low.
export function flatness(pixels, w, h, box) {
  const x0 = Math.max(0, Math.round(box.cx - box.w * 0.3)), x1 = Math.min(w - 2, Math.round(box.cx + box.w * 0.3));
  const y0 = Math.max(0, Math.round(box.cy - box.h * 0.3)), y1 = Math.min(h - 2, Math.round(box.cy + box.h * 0.3));
  let flat = 0, total = 0;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const o = (y * w + x) * 4, r = o + 4, b = o + w * 4;
      let diff = 0;
      for (let c = 0; c < 3; c++) {
        diff = Math.max(diff, Math.abs(pixels[o + c] - pixels[r + c]), Math.abs(pixels[o + c] - pixels[b + c]));
      }
      if (diff <= 2) flat++;
      total++;
    }
  }
  return total ? flat / total : 0;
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
    if (picked.length && e[0] < picked[0].count * 0.12) break;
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
export function analyseFace(pixels, lab, w, h, subject, box) {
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
  const rx0 = clampX(cx - bw * 0.8), rx1 = clampX(cx + bw * 0.8);
  const ry0 = clampY(cy - bh * 0.6), ry1 = clampY(cy + bh * 0.95);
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
  if (chinY >= limit - 1) chinY = cy + bh * 0.47;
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
  const chin = { x: chinX, y: chinY };
  const jaw = [...leftSide, chin, ...rightSide.reverse()];
  const faceW = Math.max(bw * 0.55, jaw[jaw.length - 1].x - jaw[0].x);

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
  const tilt = Math.max(-0.4, Math.min(0.4, Math.atan2(chinX - cx, chinY - cy) * 0.8));
  const down = { x: Math.sin(tilt), y: Math.cos(tilt) };
  const right = { x: down.y, y: -down.x };

  // Hair: most common non-skin colour of the character above the eyes.
  const above = region(cx - bw * 0.75, cx + bw * 0.75, cy - bh * 0.95, cy - bh * 0.12);
  const hair = dominantColours(pixels, lab, (fn) => above((i) => {
    if (subject[i] > 0.5 && labDistance(lab, i, skin) > 0.08) fn(i);
  }), 4);

  // Beard paint: the hair colour pushed towards black, with a lighter tone
  // for highlights and a darker one for the ink line.
  let tone = null;
  if (hair.length) {
    const hairL = hair[0][0] / L_WEIGHT;
    const baseL = Math.max(0.13, Math.min(0.3, hairL * 0.55));
    const keep = 0.7 * Math.min(1, baseL / Math.max(0.05, hairL));
    const a = hair[0][1] * keep, b = hair[0][2] * keep;
    tone = { base: cssFromLab(baseL, a, b), light: cssFromLab(baseL + 0.17, a * 1.2, b * 1.2), line: cssFromLab(baseL * 0.4, a * 0.4, b * 0.4) };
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
    lineWidth: Math.max(1.2, bw * 0.011),
    noseBase: { x: mouth.x - down.x * bh * 0.09, y: mouth.top - bh * 0.09 },
    lipTop: { x: mouth.x, y: mouth.top - bh * 0.012 },
    lipBottom: { x: mouth.x, y: mouth.bottom },
    mouthL: { x: mouth.x - halfMouth, y: (mouth.top + mouth.bottom) / 2 },
    mouthR: { x: mouth.x + halfMouth, y: (mouth.top + mouth.bottom) / 2 },
    skin, hair,
    bounds: { x0: cx - bw * 0.5, x1: cx + bw * 0.5, y0: cy - bh * 0.5, y1: chinY, clothesFrom: cy + bh * 0.15 },
  };
}

// Clothes on a drawing: whatever belongs to the character that is not a
// face, not skin and not hair.
export function clothesAlpha(lab, w, h, subject, faces) {
  const alpha = new Float32Array(w * h);
  // Clothes sit below the face; this keeps hair ornaments and hats out.
  const topOfFaces = Math.min(...faces.map((f) => f.bounds.clothesFrom));
  for (let y = Math.max(0, Math.floor(topOfFaces)); y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (subject[i] <= 0.5) continue;
      let keep = true;
      for (const face of faces) {
        const b = face.bounds;
        if (x >= b.x0 && x <= b.x1 && y >= b.y0 && y <= b.y1) { keep = false; break; }
        if (labDistance(lab, i, face.skin) < 0.04) { keep = false; break; }
        for (const hair of face.hair) {
          if (labDistance(lab, i, hair) < 0.055) { keep = false; break; }
        }
        if (!keep) break;
      }
      if (keep) alpha[i] = 1;
    }
  }
  return boxBlur(alpha, w, h, 1);
}
