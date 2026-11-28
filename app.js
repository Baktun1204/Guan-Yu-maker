import {
  FilesetResolver,
  ImageSegmenter,
  FaceLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const SEGMENTER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

// Category indices of the selfie_multiclass segmentation model.
const CLASS_BACKGROUND = 0;
const CLASS_FACE_SKIN = 3;
const CLASS_CLOTHES = 4;

const MAX_SIDE = 1280;

const $ = (id) => document.getElementById(id);
const drop = $("drop");
const fileInput = $("file");
const statusEl = $("status");
const resultEl = $("result");
const actionsEl = $("actions");
const beforeCanvas = $("before");
const afterCanvas = $("after");
const downloadLink = $("download");

let modelsPromise = null;
let busy = false;

function setStatus(text, kind = "") {
  statusEl.textContent = text;
  statusEl.className = "status" + (kind ? " " + kind : "");
}

function loadModels() {
  if (!modelsPromise) {
    modelsPromise = (async () => {
      const fileset = await FilesetResolver.forVisionTasks(WASM_URL);
      const [segmenter, faceLandmarker] = await Promise.all([
        ImageSegmenter.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: SEGMENTER_MODEL, delegate: "CPU" },
          runningMode: "IMAGE",
          outputCategoryMask: true,
          outputConfidenceMasks: false,
        }),
        FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: FACE_MODEL, delegate: "CPU" },
          runningMode: "IMAGE",
          numFaces: 5,
        }),
      ]);
      return { segmenter, faceLandmarker };
    })();
    modelsPromise.catch(() => { modelsPromise = null; });
  }
  return modelsPromise;
}

async function decodeImage(file) {
  if ("createImageBitmap" in window) {
    try {
      return await createImageBitmap(file, { imageOrientation: "from-image" });
    } catch { /* fall through to <img> decoding */ }
  }
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  } finally {
    URL.revokeObjectURL(url);
  }
}

// ---------- segmentation ----------

function segment(segmenter, canvas) {
  const result = segmenter.segment(canvas);
  const mask = result.categoryMask;
  const out = {
    data: mask.getAsUint8Array().slice(),
    width: mask.width,
    height: mask.height,
  };
  result.close?.();
  return out;
}

// Resample the category mask to canvas size as a soft 0..1 map for one class.
function classAlpha(mask, cls, w, h) {
  const alpha = new Float32Array(w * h);
  const sx = mask.width / w;
  const sy = mask.height / h;
  for (let y = 0; y < h; y++) {
    const my = Math.min(mask.height - 1, (y * sy) | 0) * mask.width;
    for (let x = 0; x < w; x++) {
      if (mask.data[my + Math.min(mask.width - 1, (x * sx) | 0)] === cls) alpha[y * w + x] = 1;
    }
  }
  return boxBlur(alpha, w, h, Math.max(1, Math.round(Math.max(w, h) / 500)));
}

function boxBlur(src, w, h, r) {
  const tmp = new Float32Array(src.length);
  const out = new Float32Array(src.length);
  const win = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let i = -r; i <= r; i++) sum += src[row + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = sum / win;
      sum += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let i = -r; i <= r; i++) sum += tmp[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = sum / win;
      sum += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
  return out;
}

// ---------- colour (OKLab) ----------

const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function rgbToOklab(r8, g8, b8, out) {
  const r = SRGB_TO_LINEAR[r8], g = SRGB_TO_LINEAR[g8], b = SRGB_TO_LINEAR[b8];
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  out[0] = 0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s;
  out[1] = 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s;
  out[2] = 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s;
}

function linearToSrgb8(c) {
  c = c <= 0 ? 0 : c >= 1 ? 1 : c;
  return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055));
}

function oklabToRgb(L, a, b, out) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  out[0] = linearToSrgb8(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
  out[1] = linearToSrgb8(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
  out[2] = linearToSrgb8(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s);
}

// Lightness matters less than hue/chroma when deciding which pixels share a
// "colour", so shading inside one garment stays in one cluster.
const L_WEIGHT = 0.35;

// Find the dominant colour(s) of the clothing with k-means. Returns the
// centroids plus a flag for which of them count as the major colour.
function findMajorColour(pixels, alpha) {
  const lab = new Float32Array(3);
  const samples = [];
  const total = alpha.length;
  let clothCount = 0;
  for (let i = 0; i < total; i++) if (alpha[i] > 0.5) clothCount++;
  if (clothCount === 0) return null;
  const step = Math.max(1, Math.floor(clothCount / 20000));
  let n = 0;
  for (let i = 0; i < total; i++) {
    if (alpha[i] <= 0.5) continue;
    if (n++ % step) continue;
    rgbToOklab(pixels[i * 4], pixels[i * 4 + 1], pixels[i * 4 + 2], lab);
    samples.push(lab[0] * L_WEIGHT, lab[1], lab[2]);
  }
  const count = samples.length / 3;
  const k = Math.min(4, count);

  // Farthest-point initialisation keeps the result deterministic.
  const cents = [samples[0], samples[1], samples[2]];
  const dist2 = (i, c) => {
    const d0 = samples[i * 3] - cents[c * 3];
    const d1 = samples[i * 3 + 1] - cents[c * 3 + 1];
    const d2 = samples[i * 3 + 2] - cents[c * 3 + 2];
    return d0 * d0 + d1 * d1 + d2 * d2;
  };
  for (let c = 1; c < k; c++) {
    let best = 0, bestD = -1;
    for (let i = 0; i < count; i++) {
      let d = Infinity;
      for (let j = 0; j < c; j++) d = Math.min(d, dist2(i, j));
      if (d > bestD) { bestD = d; best = i; }
    }
    cents.push(samples[best * 3], samples[best * 3 + 1], samples[best * 3 + 2]);
  }

  const sizes = new Array(k).fill(0);
  for (let iter = 0; iter < 10; iter++) {
    const sums = new Float64Array(k * 3);
    sizes.fill(0);
    for (let i = 0; i < count; i++) {
      let best = 0, bestD = Infinity;
      for (let c = 0; c < k; c++) {
        const d = dist2(i, c);
        if (d < bestD) { bestD = d; best = c; }
      }
      sizes[best]++;
      sums[best * 3] += samples[i * 3];
      sums[best * 3 + 1] += samples[i * 3 + 1];
      sums[best * 3 + 2] += samples[i * 3 + 2];
    }
    for (let c = 0; c < k; c++) {
      if (!sizes[c]) continue;
      cents[c * 3] = sums[c * 3] / sizes[c];
      cents[c * 3 + 1] = sums[c * 3 + 1] / sizes[c];
      cents[c * 3 + 2] = sums[c * 3 + 2] / sizes[c];
    }
  }

  let major = 0;
  for (let c = 1; c < k; c++) if (sizes[c] > sizes[major]) major = c;
  const isMajor = [];
  for (let c = 0; c < k; c++) {
    const dL = Math.abs(cents[c * 3] - cents[major * 3]) / L_WEIGHT;
    const dChroma = Math.hypot(cents[c * 3 + 1] - cents[major * 3 + 1], cents[c * 3 + 2] - cents[major * 3 + 2]);
    // Clusters that are just a lighter or darker shade of the major colour
    // (same hue, moderate lightness gap) belong to it too.
    isMajor.push(sizes[c] > 0 && dChroma < 0.045 && dL < 0.3);
  }
  return { cents, isMajor, k };
}

const GREEN_HUE = (148 * Math.PI) / 180;
const GREEN_A = Math.cos(GREEN_HUE);
const GREEN_B = Math.sin(GREEN_HUE);

function recolourClothes(ctx, w, h, alpha) {
  const image = ctx.getImageData(0, 0, w, h);
  const px = image.data;
  const clusters = findMajorColour(px, alpha);
  if (!clusters) return false;
  const { cents, isMajor, k } = clusters;
  const lab = new Float32Array(3);
  const rgb = [0, 0, 0];

  for (let i = 0; i < alpha.length; i++) {
    const a = alpha[i];
    if (a < 0.02) continue;
    const o = i * 4;
    rgbToOklab(px[o], px[o + 1], px[o + 2], lab);

    let dMajor = Infinity, dOther = Infinity;
    for (let c = 0; c < k; c++) {
      const d0 = lab[0] * L_WEIGHT - cents[c * 3];
      const d1 = lab[1] - cents[c * 3 + 1];
      const d2 = lab[2] - cents[c * 3 + 2];
      const d = Math.sqrt(d0 * d0 + d1 * d1 + d2 * d2);
      if (isMajor[c]) { if (d < dMajor) dMajor = d; }
      else if (d < dOther) dOther = d;
    }
    let weight = 1;
    if (dOther !== Infinity) {
      const t = Math.min(1, Math.max(0, (dOther / (dMajor + dOther + 1e-6) - 0.4) / 0.2));
      weight = t * t * (3 - 2 * t);
    }
    weight *= a;
    if (weight < 0.01) continue;

    // Keep the shading, swap the colour. Lightness is compressed so that
    // white cloth becomes pale green and black cloth becomes dark green.
    const L = 0.2 + 0.62 * lab[0];
    const chromaIn = Math.hypot(lab[1], lab[2]);
    const roomForChroma = 1 - Math.abs(2 * L - 1) ** 3;
    const C = Math.min(0.15, Math.max(0.095, chromaIn * 0.8 + 0.05)) * roomForChroma;
    oklabToRgb(L, C * GREEN_A, C * GREEN_B, rgb);

    px[o] += (rgb[0] - px[o]) * weight;
    px[o + 1] += (rgb[1] - px[o + 1]) * weight;
    px[o + 2] += (rgb[2] - px[o + 2]) * weight;
  }
  ctx.putImageData(image, 0, 0);
  return true;
}

// ---------- beard ----------

const add = (p, v, s = 1) => ({ x: p.x + v.x * s, y: p.y + v.y * s });
const lerp = (p, q, t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);

// Deterministic PRNG so the same image always gets the same beard.
function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const JAW_CONTOUR = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361];

// Face geometry from MediaPipe face mesh landmarks.
function faceFromLandmarks(lm, w, h) {
  const p = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  const sideL = p(234), sideR = p(454);
  const faceW = dist(sideL, sideR);
  const right = { x: (sideR.x - sideL.x) / faceW, y: (sideR.y - sideL.y) / faceW };
  const down = { x: -right.y, y: right.x };
  return {
    right, down, faceW,
    faceH: dist(p(10), p(152)),
    chin: p(152),
    noseBase: p(2),
    lipTop: p(0),
    lipBottom: p(17),
    mouthL: p(61),
    mouthR: p(291),
    jaw: JAW_CONTOUR.map(p), // jaw corner to jaw corner, left to right
  };
}

// Rough face geometry from the face-skin segmentation region, used for drawn
// characters and other faces the landmark model does not recognise.
function faceFromMask(mask, w, h) {
  let minX = Infinity, maxX = -1, minY = Infinity, maxY = -1, count = 0;
  for (let y = 0; y < mask.height; y++) {
    for (let x = 0; x < mask.width; x++) {
      if (mask.data[y * mask.width + x] !== CLASS_FACE_SKIN) continue;
      count++;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
  }
  if (count < mask.width * mask.height * 0.003) return null;
  const sx = w / mask.width, sy = h / mask.height;
  const x0 = minX * sx, x1 = (maxX + 1) * sx, y0 = minY * sy, y1 = (maxY + 1) * sy;
  const faceW = x1 - x0, faceH = y1 - y0, cx = (x0 + x1) / 2;
  const at = (fx, fy) => ({ x: cx + fx * faceW, y: y0 + fy * faceH });
  const jaw = [];
  for (let i = 0; i <= 16; i++) {
    const angle = (Math.PI * i) / 16;
    jaw.push(at(-0.46 * Math.cos(angle), 0.7 + 0.3 * Math.sin(angle)));
  }
  return {
    right: { x: 1, y: 0 }, down: { x: 0, y: 1 }, faceW, faceH,
    chin: at(0, 1),
    noseBase: at(0, 0.62),
    lipTop: at(0, 0.7),
    lipBottom: at(0, 0.82),
    mouthL: at(-0.17, 0.76),
    mouthR: at(0.17, 0.76),
    jaw,
  };
}

function pointAlong(points, t) {
  const lengths = [0];
  for (let i = 1; i < points.length; i++) lengths.push(lengths[i - 1] + dist(points[i - 1], points[i]));
  const target = t * lengths[lengths.length - 1];
  for (let i = 1; i < points.length; i++) {
    if (target <= lengths[i]) {
      const span = lengths[i] - lengths[i - 1] || 1;
      return lerp(points[i - 1], points[i], (target - lengths[i - 1]) / span);
    }
  }
  return points[points.length - 1];
}

// Stroke one hair that fades in at the root and thins out at the tip.
function strokeHair(ctx, s, tone, alpha, width, fadeIn) {
  const grad = ctx.createLinearGradient(s.start.x, s.start.y, s.end.x, s.end.y);
  const rgb = `${tone | 0}, ${(tone * 0.94) | 0}, ${(tone * 0.88) | 0}`;
  grad.addColorStop(0, `rgba(${rgb}, ${fadeIn ? 0 : alpha})`);
  grad.addColorStop(fadeIn || 0.01, `rgba(${rgb}, ${alpha})`);
  grad.addColorStop(0.72, `rgba(${rgb}, ${alpha})`);
  grad.addColorStop(1, `rgba(${rgb}, 0)`);
  ctx.strokeStyle = grad;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(s.start.x, s.start.y);
  ctx.bezierCurveTo(s.c1.x, s.c1.y, s.c2.x, s.c2.y, s.end.x, s.end.y);
  ctx.stroke();
}

function drawBeard(ctx, face, seed) {
  const rand = mulberry32(seed);
  const { right, down, faceW, faceH, chin, jaw } = face;
  const length = faceH * 1.7;
  const jawL = jaw[0], jawR = jaw[jaw.length - 1];

  // Upper edge of the beard: from each jaw corner, across the lower cheek,
  // in under the mouth corners and beneath the lower lip.
  const underLip = add(face.lipBottom, down, faceH * 0.03);
  const underL = add(add(face.mouthL, down, faceH * 0.09), right, -faceW * 0.06);
  const underR = add(add(face.mouthR, down, faceH * 0.09), right, faceW * 0.06);
  const cheekL = lerp(jawL, underL, 0.5);
  const cheekR = lerp(jawR, underR, 0.5);
  const hairline = [
    jawL, add(cheekL, down, faceH * 0.03), underL, underLip, underR, add(cheekR, down, faceH * 0.03), jawR,
  ];

  // t: position across the face (0 left .. 1 right).
  // depth: where the hair is rooted (0 on the hairline .. 1 on the jaw edge).
  // reachScale: how far down this hair hangs relative to the full length.
  const strand = (t, depth, reachScale) => {
    const side = 2 * t - 1;
    const wobble = () => (rand() - 0.5) * faceW;
    const start = lerp(pointAlong(hairline, t), pointAlong(jaw, t), depth);
    const reach = length * reachScale * (1 - 0.38 * Math.abs(side) ** 1.5);
    const end = add(add(chin, down, reach), right, side * faceW * 0.15 * reachScale + wobble() * 0.09);
    const c1 = add(add(start, down, faceH * 0.28), right, side * faceW * 0.04);
    const c2 = add(add(chin, down, reach * 0.5), right, side * faceW * 0.3 + wobble() * 0.07);
    return { start, c1, c2, end };
  };

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Dense dark body so skin and collar do not show through.
  for (let i = 0; i <= 140; i++) {
    const s = strand(i / 140, rand(), 0.72 + rand() * 0.2);
    strokeHair(ctx, s, 10, 0.95, faceW * 0.035, 0.1);
  }

  // Individual hairs for texture, with ragged lengths and a feathered root.
  for (let i = 0; i < 1500; i++) {
    const s = strand(rand(), rand() * rand(), 1 - 0.5 * rand() ** 2);
    const highlight = rand() > 0.88;
    strokeHair(
      ctx, s,
      highlight ? 48 + rand() * 26 : 6 + rand() * 22,
      highlight ? 0.5 : 0.85,
      faceW * (0.003 + rand() * 0.006),
      0.05,
    );
  }

  // Moustache: two whiskers from under the nose, along the upper lip, then
  // drooping past the mouth corners into long tails.
  for (const dir of [-1, 1]) {
    const corner = dir < 0 ? face.mouthL : face.mouthR;
    for (let i = 0; i < 150; i++) {
      const jitter = (scale) => (rand() - 0.5) * faceW * scale;
      const rootHeight = 0.25 + rand() * 0.6; // nose base (0) .. lip top (1)
      // Roots are spread along the whole upper lip, hugging the lip further out.
      const across = rand() ** 1.4 * 0.85;
      const start = lerp(lerp(face.noseBase, face.lipTop, rootHeight), add(corner, down, -faceH * 0.035), across);
      const overLip = add(lerp(start, corner, 0.65), down, -faceH * 0.02 + jitter(0.012));
      const pastCorner = add(add(corner, right, dir * faceW * 0.07 + jitter(0.03)), down, faceH * 0.08 + jitter(0.03));
      const end = add(
        add(corner, right, dir * faceW * 0.05 + jitter(0.07)),
        down, faceH * (0.35 + rand() * 0.6),
      );
      const highlight = rand() > 0.9;
      strokeHair(
        ctx, { start, c1: overLip, c2: pastCorner, end },
        highlight ? 50 + rand() * 20 : 6 + rand() * 20,
        0.9,
        faceW * (0.004 + rand() * 0.007),
        0,
      );
    }
  }
  ctx.restore();
}

// ---------- pipeline ----------

async function guanYuify(file) {
  setStatus("Loading models (first time takes a moment)", "busy");
  const [{ segmenter, faceLandmarker }, bitmap] = await Promise.all([loadModels(), decodeImage(file)]);

  const srcW = bitmap.width || bitmap.naturalWidth;
  const srcH = bitmap.height || bitmap.naturalHeight;
  const scale = Math.min(1, MAX_SIDE / Math.max(srcW, srcH));
  const w = Math.max(1, Math.round(srcW * scale));
  const h = Math.max(1, Math.round(srcH * scale));

  for (const c of [beforeCanvas, afterCanvas]) { c.width = w; c.height = h; }
  // Flatten transparency onto white so cut-out characters are not seen on black.
  const ctx = afterCanvas.getContext("2d", { willReadFrequently: true });
  for (const c of [beforeCanvas.getContext("2d"), ctx]) {
    c.fillStyle = "#fff";
    c.fillRect(0, 0, w, h);
    c.drawImage(bitmap, 0, 0, w, h);
  }
  bitmap.close?.();

  setStatus("Looking for a person or character", "busy");
  await new Promise((r) => setTimeout(r, 30)); // let the status paint

  const mask = segment(segmenter, beforeCanvas);
  const faceResult = faceLandmarker.detect(beforeCanvas);
  const faces = (faceResult.faceLandmarks || []).map((lm) => faceFromLandmarks(lm, w, h));

  let subjectPixels = 0;
  for (let i = 0; i < mask.data.length; i++) if (mask.data[i] !== CLASS_BACKGROUND) subjectPixels++;
  const subjectShare = subjectPixels / mask.data.length;

  if (!faces.length) {
    const guess = faceFromMask(mask, w, h);
    if (guess) faces.push(guess);
  }

  if (!faces.length && subjectShare < 0.04) {
    return { ok: false };
  }

  const clothes = classAlpha(mask, CLASS_CLOTHES, w, h);
  const recoloured = recolourClothes(ctx, w, h, clothes);

  // Draw far (small) faces first so nearer beards overlap them.
  faces.sort((a, b) => a.faceW - b.faceW);
  faces.forEach((face, i) => drawBeard(ctx, face, 1800 + i * 97 + Math.round(face.faceW)));

  return { ok: true, recoloured, bearded: faces.length };
}

async function handleFile(file) {
  if (busy || !file) return;
  if (!file.type.startsWith("image/")) {
    setStatus("That file is not an image. Try a JPG, PNG or WebP.", "error");
    return;
  }
  busy = true;
  resultEl.hidden = true;
  actionsEl.hidden = true;
  try {
    const outcome = await guanYuify(file);
    if (!outcome.ok) {
      setStatus("No person or character found in that image. Try one where they are larger and clearly visible.", "error");
      return;
    }
    afterCanvas.toBlob((blob) => {
      if (downloadLink.href) URL.revokeObjectURL(downloadLink.href);
      downloadLink.href = URL.createObjectURL(blob);
    }, "image/png");
    resultEl.hidden = false;
    actionsEl.hidden = false;
    const notes = [];
    if (!outcome.recoloured) notes.push("no clothes were found to turn green");
    if (!outcome.bearded) notes.push("no face was found for the beard");
    setStatus(notes.length ? `Done, but ${notes.join(" and ")}.` : "Done. Behold the God of War.");
    resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    console.error(err);
    setStatus("Something went wrong while processing that image. Check your connection and try again.", "error");
  } finally {
    busy = false;
    fileInput.value = "";
  }
}

drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
$("again").addEventListener("click", () => fileInput.click());

for (const type of ["dragenter", "dragover"]) {
  drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
}
for (const type of ["dragleave", "drop"]) {
  drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
}
drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) handleFile(item.getAsFile());
});

// Warm the models up in the background so the first upload is faster.
loadModels().catch(() => {});
