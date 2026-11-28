import {
  FilesetResolver,
  ImageSegmenter,
  FaceLandmarker,
  FaceDetector,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

import { boxBlur, rgbToOklab, oklabToRgb, recolourClothes } from "./colour.js";
import { drawBeard, dist } from "./beard.js";
import { detectAnimeFaces, subjectMask, flatness, weightedLab, analyseFace, clothesAlpha } from "./anime.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const SEGMENTER_MODEL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
const FACE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";

const FACE_BOX_MODEL =
  "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite";
const POSE_MODEL =
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";

// Category indices of the selfie_multiclass segmentation model.
const CLASS_BACKGROUND = 0;
const CLASS_HAIR = 1;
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
      const [segmenter, faceLandmarker, faceDetector, poseLandmarker] = await Promise.all([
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
          minFaceDetectionConfidence: 0.3,
          minFacePresenceConfidence: 0.3,
        }),
        // The two below catch faces the mesh model misses: profiles and
        // small, distant faces.
        FaceDetector.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: FACE_BOX_MODEL, delegate: "CPU" },
          runningMode: "IMAGE",
          minDetectionConfidence: 0.4,
        }),
        PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: POSE_MODEL, delegate: "CPU" },
          runningMode: "IMAGE",
          numPoses: 4,
        }),
      ]);
      return { segmenter, faceLandmarker, faceDetector, poseLandmarker };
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

// ---------- face geometry (photos) ----------

const JAW_CONTOUR = [132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361];

// Face geometry from MediaPipe face mesh landmarks.
function faceFromLandmarks(lm, w, h) {
  const p = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
  const sideL = p(234), sideR = p(454);
  const faceW = dist(sideL, sideR);
  const right = { x: (sideR.x - sideL.x) / faceW, y: (sideR.y - sideL.y) / faceW };
  const down = { x: -right.y, y: right.x };
  const top = p(10), chin = p(152);
  return {
    right, down, faceW,
    faceH: dist(top, chin),
    chin,
    noseBase: p(2),
    lipTop: p(0),
    lipBottom: p(17),
    mouthL: p(61),
    mouthR: p(291),
    jaw: JAW_CONTOUR.map(p), // jaw corner to jaw corner, left to right
    sideburnL: [p(127), p(234), p(93), p(132)],
    sideburnR: [p(356), p(454), p(323), p(361)],
    cheekL: p(50),
    cheekR: p(280),
    box: { cx: (sideL.x + sideR.x) / 2, cy: (top.y + chin.y) / 2, w: faceW, h: dist(top, chin) },
  };
}

// Face geometry from a handful of keypoints (eyes, nose, mouth). Used when
// the mesh model fails, which is mostly side-on faces, so this models how
// the jaw and mouth foreshorten as the head turns.
function faceFromKeypoints({ eyes, nose, mouth }) {
  const u = dist(eyes, mouth); // eye line to mouth: stable however the head turns
  if (!(u > 5)) return null;
  const down = { x: (mouth.x - eyes.x) / u, y: (mouth.y - eyes.y) / u };
  const right = { x: down.y, y: -down.x };
  // How far the nose sticks out sideways tells us the turn: -1 facing left,
  // 0 facing the camera, +1 facing right.
  const turn = Math.max(-1, Math.min(1, ((nose.x - eyes.x) * right.x + (nose.y - eyes.y) * right.y) / u / 0.45));
  const toRight = Math.max(0, turn), toLeft = Math.max(0, -turn);
  const at = (p, r, d) => ({ x: p.x + right.x * r * u + down.x * d * u, y: p.y + right.y * r * u + down.y * d * u });

  const chin = at(mouth, -turn * 0.1, 0.62);
  // The near side of the jaw runs back towards the ear; the far side
  // collapses into the front outline of the chin.
  const halfL = 0.85 + 0.6 * toRight - 0.73 * toLeft;
  const halfR = 0.85 + 0.6 * toLeft - 0.73 * toRight;
  const cornerL = at(chin, -halfL, -0.72), cornerR = at(chin, halfR, -0.72);
  const jaw = [];
  for (let i = 0; i <= 8; i++) {
    const t = i / 8;
    jaw.push({
      x: cornerL.x + (chin.x - cornerL.x) * t + down.x * 0,
      y: cornerL.y + (chin.y - cornerL.y) * Math.sin((t * Math.PI) / 2),
    });
  }
  for (let i = 7; i >= 0; i--) {
    const t = i / 8;
    jaw.push({
      x: cornerR.x + (chin.x - cornerR.x) * t,
      y: cornerR.y + (chin.y - cornerR.y) * Math.sin((t * Math.PI) / 2),
    });
  }
  const mouthHalfL = 0.38 * (1 - 0.2 * toRight - 0.87 * toLeft);
  const mouthHalfR = 0.38 * (1 - 0.2 * toLeft - 0.87 * toRight);
  const faceW = Math.max(1.5, halfL + halfR) * 1.1 * u;
  const face = {
    right, down, faceW, faceH: 2.6 * u, chin, jaw,
    noseBase: at(mouth, turn * 0.12, -0.33),
    lipTop: at(mouth, 0, -0.1),
    lipBottom: at(mouth, 0, 0.12),
    mouthL: at(mouth, -mouthHalfL, 0),
    mouthR: at(mouth, mouthHalfR, 0),
    hangFrom: at(chin, -turn * 0.4, 0),
    spread: faceW * (1 - 0.35 * Math.abs(turn)),
    box: { cx: eyes.x - right.x * turn * 0.5 * u, cy: (eyes.y + mouth.y) / 2, w: 1.6 * u, h: 1.8 * u },
  };
  if (turn > 0.55) face.moustacheSides = [-1];
  if (turn < -0.55) face.moustacheSides = [1];
  return face;
}

const midpoint = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

// Keypoint sets for every face the box detector and the pose model can see.
function sparseFaces(faceDetector, poseLandmarker, canvas) {
  const w = canvas.width, h = canvas.height;
  const found = [];
  for (const d of faceDetector.detect(canvas).detections || []) {
    const k = d.keypoints.map((p) => ({ x: p.x * w, y: p.y * h }));
    if (k.length >= 4) found.push({ eyes: midpoint(k[0], k[1]), nose: k[2], mouth: k[3] });
  }
  for (const lm of poseLandmarker.detect(canvas).landmarks || []) {
    const p = (i) => ({ x: lm[i].x * w, y: lm[i].y * h });
    if ([0, 2, 5, 9, 10].some((i) => (lm[i].visibility ?? 1) < 0.6)) continue;
    found.push({ eyes: midpoint(p(2), p(5)), nose: p(0), mouth: midpoint(p(9), p(10)) });
  }
  return found;
}

// Try the mesh model again on an enlarged crop around a face it missed.
function meshOnCrop(faceLandmarker, canvas, centre, size) {
  const side = Math.max(32, Math.round(size));
  const x0 = Math.round(centre.x - side / 2), y0 = Math.round(centre.y - side / 2);
  const crop = document.createElement("canvas");
  crop.width = crop.height = 512;
  const cctx = crop.getContext("2d");
  cctx.fillStyle = "#777";
  cctx.fillRect(0, 0, 512, 512);
  cctx.drawImage(canvas, x0, y0, side, side, 0, 0, 512, 512);
  const lm = faceLandmarker.detect(crop).faceLandmarks?.[0];
  if (!lm) return null;
  // Re-express the landmarks in whole-image coordinates.
  return lm.map((p) => ({ x: (x0 + p.x * side) / canvas.width, y: (y0 + p.y * side) / canvas.height }));
}

// Every photographic face we can find, best geometry first.
function findPhotoFaces({ faceLandmarker, faceDetector, poseLandmarker }, canvas) {
  const w = canvas.width, h = canvas.height;
  const faces = (faceLandmarker.detect(canvas).faceLandmarks || []).map((lm) => faceFromLandmarks(lm, w, h));
  const taken = (point, reach) => faces.some((f) => dist(f.chin, point) < Math.max(f.faceW, reach) * 0.7);
  for (const keys of sparseFaces(faceDetector, poseLandmarker, canvas)) {
    const u = dist(keys.eyes, keys.mouth);
    const roughChin = { x: keys.mouth.x + (keys.mouth.x - keys.eyes.x) * 0.6, y: keys.mouth.y + (keys.mouth.y - keys.eyes.y) * 0.6 };
    if (taken(roughChin, u * 2)) continue;
    const lm = meshOnCrop(faceLandmarker, canvas, midpoint(keys.eyes, keys.mouth), u * 6);
    const face = lm ? faceFromLandmarks(lm, w, h) : faceFromKeypoints(keys);
    // A mesh fitted to a crop must agree with the keypoints that prompted it.
    const usable = face && (!lm || dist(face.chin, roughChin) < u * 1.2) ? face : faceFromKeypoints(keys);
    if (usable && !taken(usable.chin, usable.faceW)) faces.push(usable);
  }
  return faces;
}

// Rough face geometry from the face-skin segmentation region, for faces the
// landmark model does not recognise.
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

// Beard colours taken from the person's own hair so the beard sits in the
// same light as the photo: near-black, tinted by the hair's shadows and shine.
function hairTone(pixels, w, h, mask) {
  const lab = new Float32Array(3);
  const samples = [];
  const sx = mask.width / w, sy = mask.height / h;
  const step = Math.max(1, Math.round(Math.sqrt((w * h) / 60000)));
  for (let y = 0; y < h; y += step) {
    const my = Math.min(mask.height - 1, (y * sy) | 0) * mask.width;
    for (let x = 0; x < w; x += step) {
      if (mask.data[my + Math.min(mask.width - 1, (x * sx) | 0)] !== CLASS_HAIR) continue;
      const o = (y * w + x) * 4;
      rgbToOklab(pixels[o], pixels[o + 1], pixels[o + 2], lab);
      samples.push([lab[0], lab[1], lab[2]]);
    }
  }
  if (samples.length < 40) return null;
  samples.sort((p, q) => p[0] - q[0]);
  const mean = (from, to) => {
    const part = samples.slice(Math.floor(samples.length * from), Math.ceil(samples.length * to));
    return [0, 1, 2].map((k) => part.reduce((sum, v) => sum + v[k], 0) / part.length);
  };
  const shadow = mean(0.05, 0.3);
  const shine = mean(0.85, 0.98);
  const rgb = [0, 0, 0];
  const toRgb = (L, a, b) => { oklabToRgb(L, a, b, rgb); return [...rgb]; };
  return {
    dark: toRgb(Math.min(0.17, Math.max(0.07, shadow[0] * 0.6)), shadow[1] * 0.5, shadow[2] * 0.5),
    light: toRgb(Math.min(0.56, Math.max(0.4, shine[0] * 0.75)), shine[1] * 0.45, shine[2] * 0.45),
  };
}

// Which side the light comes from, judged by comparing the two cheeks.
function lightDirection(pixels, w, h, face) {
  const lab = new Float32Array(3);
  const brightness = (p) => {
    const r = Math.max(2, Math.round(face.faceW * 0.05));
    let sum = 0, n = 0;
    for (let y = Math.round(p.y) - r; y <= p.y + r; y += 2) {
      for (let x = Math.round(p.x) - r; x <= p.x + r; x += 2) {
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        const o = (y * w + x) * 4;
        rgbToOklab(pixels[o], pixels[o + 1], pixels[o + 2], lab);
        sum += lab[0];
        n++;
      }
    }
    return n ? sum / n : 0.5;
  };
  return { side: Math.max(-1, Math.min(1, (brightness(face.cheekR) - brightness(face.cheekL)) * 5)) };
}

// ---------- pipeline ----------

const nextPaint = () => new Promise((r) => setTimeout(r, 30));

// Faces flatter than this are treated as drawings rather than photographs.
const DRAWING_FLATNESS = 0.5;

async function guanYuify(file) {
  setStatus("Loading models (first time takes a moment)", "busy");
  const [models, bitmap] = await Promise.all([loadModels(), decodeImage(file)]);
  const { segmenter } = models;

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
  await nextPaint();

  const original = ctx.getImageData(0, 0, w, h).data;
  const mask = segment(segmenter, beforeCanvas);
  const photoFaces = findPhotoFaces(models, beforeCanvas);

  // Photo faces have skin texture; drawn faces are flat colour. Only look
  // for a drawn character when no textured photo face was found.
  const photoFlatness = photoFaces.map((f) => flatness(original, w, h, f.box));
  const looksDrawn = !photoFaces.length || Math.max(...photoFlatness) > DRAWING_FLATNESS;
  const debug = (window.__guanYuDebug = { path: "photo", photoFaces: photoFaces.length, photoFlatness });

  if (looksDrawn) {
    setStatus("Looking for a drawn character", "busy");
    await nextPaint();
    const boxes = (await detectAnimeFaces(beforeCanvas)).slice(0, 6);
    debug.animeFlatness = boxes.map((b) => flatness(original, w, h, b));
    // The drawing detector also fires on real faces, so a box with photo-like
    // texture only counts when nothing else recognised the image.
    const drawn = boxes.filter((b, i) => !photoFaces.length || debug.animeFlatness[i] > DRAWING_FLATNESS * 0.6);
    if (drawn.length) {
      const subject = await subjectMask(beforeCanvas);
      const lab = weightedLab(original, w * h);
      const faces = drawn.map((box) => analyseFace(original, lab, w, h, subject, box)).filter(Boolean);
      if (faces.length) {
        debug.path = "drawing";
        const recoloured = recolourClothes(ctx, w, h, clothesAlpha(lab, w, h, subject, faces), { protectInk: true });
        faces.sort((a, b) => a.faceW - b.faceW);
        faces.forEach((face, i) => drawBeard(ctx, face, 1800 + i * 97 + Math.round(face.faceW)));
        return { ok: true, recoloured, bearded: faces.length };
      }
    }
  }

  const faces = photoFaces;
  if (!faces.length) {
    const guess = faceFromMask(mask, w, h);
    if (guess) faces.push(guess);
  }
  let subjectPixels = 0;
  for (let i = 0; i < mask.data.length; i++) if (mask.data[i] !== CLASS_BACKGROUND) subjectPixels++;
  if (!faces.length && subjectPixels / mask.data.length < 0.04) return { ok: false };

  const recoloured = recolourClothes(ctx, w, h, classAlpha(mask, CLASS_CLOTHES, w, h));

  // Draw far (small) faces first so nearer beards overlap them.
  const tone = hairTone(original, w, h, mask);
  faces.sort((a, b) => a.faceW - b.faceW);
  faces.forEach((face, i) => {
    if (tone) face.tone = tone;
    if (face.cheekL) face.light = lightDirection(original, w, h, face);
    drawBeard(ctx, face, 1800 + i * 97 + Math.round(face.faceW));
  });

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
