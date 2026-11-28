import {
  FilesetResolver,
  ImageSegmenter,
  FaceLandmarker,
  FaceDetector,
  PoseLandmarker,
} from "./vendor/mediapipe/vision_bundle.mjs";

import { boxBlur, rgbToOklab, oklabToRgb, recolourClothes } from "./colour.js";
import { drawBeard, dist } from "./beard.js";
import { detectAnimeFaces, drawnProbability, faceLandmarks, subjectMask, weightedLab, analyseFace, clothesAlpha, releaseDrawingModels } from "./anime.js";
import { scratch, context, release } from "./canvas.js";

// Everything is served from this site: no third-party hosts to be blocked.
const local = (path) => new URL(path, import.meta.url).href;
const WASM_URL = local("./vendor/mediapipe/wasm");
const SEGMENTER_MODEL = local("./models/photo/selfie_multiclass.tflite");
const FACE_MODEL = local("./models/photo/face_landmarker.task");
const FACE_BOX_MODEL = local("./models/photo/face_detector.tflite");
const POSE_MODEL = local("./models/photo/pose_landmarker_lite.task");

// Phones have far less memory to spare than desktops.
const SMALL_DEVICE = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) ||
  (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));

// Category indices of the selfie_multiclass segmentation model.
const CLASS_BACKGROUND = 0;
const CLASS_HAIR = 1;
const CLASS_BODY_SKIN = 2;
const CLASS_FACE_SKIN = 3;
const CLASS_CLOTHES = 4;

const MAX_SIDE = SMALL_DEVICE ? 1024 : 1280;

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
      // One after another: loading everything at once can exhaust a phone.
      const segmenter = await ImageSegmenter.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: SEGMENTER_MODEL, delegate: "CPU" },
        runningMode: "IMAGE",
        outputCategoryMask: true,
        outputConfidenceMasks: false,
      });
      const faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: FACE_MODEL, delegate: "CPU" },
        runningMode: "IMAGE",
        numFaces: 5,
        minFaceDetectionConfidence: 0.3,
        minFacePresenceConfidence: 0.3,
      });
      // The two below catch faces the mesh model misses (profiles, small or
      // distant faces). They are helpers: the site still works without them.
      const optional = async (create) => {
        try { return await create(); } catch (err) { console.warn(err); return null; }
      };
      const faceDetector = await optional(() => FaceDetector.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: FACE_BOX_MODEL, delegate: "CPU" },
        runningMode: "IMAGE",
        minDetectionConfidence: 0.5,
      }));
      const poseLandmarker = await optional(() => PoseLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: POSE_MODEL, delegate: "CPU" },
        runningMode: "IMAGE",
        numPoses: 4,
      }));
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

// Segments the whole canvas, or just `rect` of it. A mask remembers which
// part of the canvas it covers, so lookups take canvas coordinates.
function segment(segmenter, canvas, rect = null) {
  let source = canvas;
  const area = rect || { x: 0, y: 0, w: canvas.width, h: canvas.height };
  if (rect) {
    const scale = Math.min(2, 640 / Math.max(rect.w, rect.h));
    source = scratch("segment-crop", Math.max(8, Math.round(rect.w * scale)), Math.max(8, Math.round(rect.h * scale)));
    context(source).drawImage(canvas, rect.x, rect.y, rect.w, rect.h, 0, 0, source.width, source.height);
  }
  const result = segmenter.segment(source);
  const mask = result.categoryMask;
  const out = { data: mask.getAsUint8Array().slice(), width: mask.width, height: mask.height, area };
  result.close?.();
  return out;
}

// Category at a canvas position, or -1 outside the mask's area.
function classAt(mask, x, y) {
  const a = mask.area;
  if (x < a.x || y < a.y || x >= a.x + a.w || y >= a.y + a.h) return -1;
  const mx = Math.min(mask.width - 1, (((x - a.x) / a.w) * mask.width) | 0);
  const my = Math.min(mask.height - 1, (((y - a.y) / a.h) * mask.height) | 0);
  return mask.data[my * mask.width + mx];
}

// A soft 0..1 map, at canvas size, of where one class is.
function classAlpha(mask, cls, w, h) {
  const alpha = new Float32Array(w * h);
  const a = mask.area;
  const x1 = Math.min(w, a.x + a.w), y1 = Math.min(h, a.y + a.h);
  for (let y = Math.max(0, a.y); y < y1; y++) {
    for (let x = Math.max(0, a.x); x < x1; x++) {
      if (classAt(mask, x, y) === cls) alpha[y * w + x] = 1;
    }
  }
  return boxBlur(alpha, w, h, Math.max(1, Math.round(Math.max(w, h) / 500)));
}

// The part of the picture one person occupies, generously.
function personArea(face, w, h) {
  const x0 = Math.max(0, Math.round(face.chin.x - face.faceW * 2.8)), x1 = Math.min(w, Math.round(face.chin.x + face.faceW * 2.8));
  const y0 = Math.max(0, Math.round(face.chin.y - face.faceH * 2.2)), y1 = Math.min(h, Math.round(face.chin.y + face.faceH * 5));
  return { x: x0, y: y0, w: Math.max(8, x1 - x0), h: Math.max(8, y1 - y0) };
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
  const top = p(10), chin = p(152), tip = p(1);
  // -1 facing left, 0 facing the camera, +1 facing right.
  const turn = Math.max(-1, Math.min(1, (((tip.x - sideL.x) * right.x + (tip.y - sideL.y) * right.y) / faceW - 0.5) * 2.4));
  return {
    turn,
    moustacheSides: turn > 0.5 ? [-1] : turn < -0.5 ? [1] : undefined,
    keys: { eyes: midpoint(p(33), p(263)), nose: tip, mouth: midpoint(p(13), p(14)) },
    right, down, faceW,
    faceH: dist(top, chin),
    chin,
    noseBase: p(2),
    lipTop: p(0),
    lipBottom: p(17),
    mouthL: p(61),
    mouthR: p(291),
    jaw: JAW_CONTOUR.map(p), // jaw corner to jaw corner, left to right
    // On a turned head the far sideburn is hidden behind the face.
    sideburnL: turn < -0.3 ? null : [p(127), p(234), p(93), p(132)],
    sideburnR: turn > 0.3 ? null : [p(356), p(454), p(323), p(361)],
    cheekL: p(50),
    cheekR: p(280),
    box: { cx: (sideL.x + sideR.x) / 2, cy: (top.y + chin.y) / 2, w: faceW, h: dist(top, chin) },
  };
}

// Face geometry from a handful of keypoints (eyes, nose, mouth). Used when
// the mesh model fails or cannot be trusted, which is mostly side-on faces,
// so this models how the jaw and mouth foreshorten as the head turns.
function faceFromKeypoints({ eyes, nose, mouth, ears }) {
  const span = dist(eyes, mouth);
  if (!(span > 5)) return null;
  const lineDown = { x: (mouth.x - eyes.x) / span, y: (mouth.y - eyes.y) / span };
  const lineRight = { x: lineDown.y, y: -lineDown.x };
  // How far the nose sticks out sideways tells us the turn: -1 facing left,
  // 0 facing the camera, +1 facing right.
  const turn = Math.max(-1, Math.min(1, ((nose.x - eyes.x) * lineRight.x + (nose.y - eyes.y) * lineRight.y) / span / 0.5));
  // Seen from the side the eye sits behind the mouth, so the eye-to-mouth
  // line leans forward. Undo that lean to get the head's real vertical.
  const lean = turn * 0.29;
  const down = {
    x: lineDown.x * Math.cos(lean) - lineDown.y * Math.sin(lean),
    y: lineDown.x * Math.sin(lean) + lineDown.y * Math.cos(lean),
  };
  const right = { x: down.y, y: -down.x };
  const u = span * Math.cos(lean); // eye line to mouth, measured down the face
  const toRight = Math.max(0, turn), toLeft = Math.max(0, -turn);
  const at = (p, r, d) => ({ x: p.x + (right.x * r + down.x * d) * u, y: p.y + (right.y * r + down.y * d) * u });

  const chin = at(mouth, -turn * 0.16, 0.64);
  // The near side of the jaw runs back towards the ear; the far side
  // collapses into the front outline of the chin.
  const halfL = 0.85 + 0.55 * toRight - 0.75 * toLeft;
  const halfR = 0.85 + 0.55 * toLeft - 0.75 * toRight;
  let cornerL = at(chin, -halfL, -0.62 + 0.2 * toLeft);
  let cornerR = at(chin, halfR, -0.62 + 0.2 * toRight);
  // On a side-on head the beard should start under the visible ear: use the
  // detected ear (the one further from the nose) when it is where an ear
  // can be.
  let sideburn = null;
  if (ears && Math.abs(turn) > 0.5) {
    const ear = dist(ears[0], nose) > dist(ears[1], nose) ? ears[0] : ears[1];
    const back = ((ear.x - chin.x) * right.x + (ear.y - chin.y) * right.y) * -Math.sign(turn) / u;
    const up = -((ear.x - chin.x) * down.x + (ear.y - chin.y) * down.y) / u;
    if (back > 0.9 && back < 2.6 && up > 0.5 && up < 2.2) {
      const corner = at(ear, Math.sign(turn) * 0.12, 0.5);
      if (turn > 0) cornerL = corner; else cornerR = corner;
      sideburn = [at(ear, Math.sign(turn) * 0.1, 0.05), corner];
    }
  }
  const jaw = [];
  // Each side runs fairly level under the cheek, then curves into the chin.
  const along = (corner, t) => {
    const flat = { x: corner.x + (chin.x - corner.x) * t, y: corner.y + (chin.y - corner.y) * t };
    const sag = (Math.sin((t * Math.PI) / 2) ** 1.5 - t) * 0.62 * u;
    return { x: flat.x + down.x * sag, y: flat.y + down.y * sag };
  };
  for (let i = 0; i <= 8; i++) jaw.push(along(cornerL, i / 8));
  for (let i = 7; i >= 0; i--) jaw.push(along(cornerR, i / 8));

  const mouthHalfL = 0.38 * (1 - 0.2 * toRight - 0.87 * toLeft);
  const mouthHalfR = 0.38 * (1 - 0.2 * toLeft - 0.87 * toRight);
  const faceW = Math.max(1.5, halfL + halfR) * 1.1 * u;
  const face = {
    right, down, faceW, faceH: 2.6 * u, chin, jaw, turn,
    noseBase: at(mouth, turn * 0.06, -0.3),
    lipTop: at(mouth, 0, -0.1),
    lipBottom: at(mouth, -turn * 0.03, 0.13),
    mouthL: at(mouth, -mouthHalfL, 0),
    mouthR: at(mouth, mouthHalfR, 0),
    hangFrom: at(chin, -turn * 0.5, 0),
    spread: faceW * (1 - 0.4 * Math.abs(turn)),
    box: { cx: eyes.x - right.x * turn * 0.45 * u, cy: (eyes.y + mouth.y) / 2, w: 1.5 * u, h: 1.7 * u },
  };
  // The far whisker disappears behind the lips as the head turns.
  if (turn > 0.4) face.moustacheSides = [-1];
  if (turn < -0.4) face.moustacheSides = [1];
  if (sideburn) face[turn > 0 ? "sideburnL" : "sideburnR"] = sideburn;
  return face;
}

const midpoint = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

// The detectors shrink the whole picture to a small square, so faces in
// wide group shots or far from the camera get lost. Besides the full
// picture, look again at overlapping square tiles of it.
function searchAreas(w, h) {
  const areas = [null];
  const side = Math.min(w, h);
  if (Math.max(w, h) / side > 1.25) {
    const long = Math.max(w, h);
    const count = Math.ceil((long - side) / (side * 0.5)) + 1;
    for (let i = 0; i < count; i++) {
      const offset = Math.round(((long - side) * i) / Math.max(1, count - 1));
      areas.push(w > h ? { x: offset, y: 0, w: side, h: side } : { x: 0, y: offset, w: side, h: side });
    }
  }
  if (side >= 480) {
    const tw = Math.round(w * 0.6), th = Math.round(h * 0.6);
    for (const [fx, fy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) areas.push({ x: (w - tw) * fx, y: (h - th) * fy, w: tw, h: th });
  }
  return areas;
}

// The full picture plus its tiles, cut once and shared by all detectors.
function searchSources(canvas) {
  const W = canvas.width, H = canvas.height;
  // Phones get the full picture and the wide-shot tiles only.
  const areas = searchAreas(W, H).filter((area, i) => !SMALL_DEVICE || i === 0 || area.w === area.h);
  return areas.map((area) => {
    if (!area) return { area: { x: 0, y: 0, w: W, h: H }, source: canvas, own: false };
    const source = document.createElement("canvas");
    source.width = area.w;
    source.height = area.h;
    context(source).drawImage(canvas, area.x, area.y, area.w, area.h, 0, 0, area.w, area.h);
    return { area, source, own: true };
  });
}

// Runs `detect` on the full picture and on every tile. `read` turns one raw
// detection into canvas-space points, or null to drop it; detections cut
// off by a tile's inner edge are dropped (the neighbouring tile has them).
function detectEverywhere(sources, W, H, detect, read) {
  const found = [];
  for (const { area: a, source } of sources) {
    const toCanvas = (p) => ({ ...p, x: a.x + p.x * a.w, y: a.y + p.y * a.h });
    const cut = (p) => {
      const m = Math.min(a.w, a.h) * 0.04;
      return (a.x > 0 && p.x < a.x + m) || (a.y > 0 && p.y < a.y + m) ||
        (a.x + a.w < W && p.x > a.x + a.w - m) || (a.y + a.h < H && p.y > a.y + a.h - m);
    };
    for (const raw of detect(source)) {
      const item = read(raw, toCanvas);
      if (item && !item.points.some(cut)) found.push(item.value);
    }
  }
  return found;
}

// Keypoint sets for every face the box detector and the pose model can see.
// Either detector may be missing (it failed to load); the other still helps.
function sparseFaces(faceDetector, poseLandmarker, sources, W, H) {
  const boxes = !faceDetector ? [] : detectEverywhere(sources, W, H, (src) => faceDetector.detect(src).detections || [], (d, toCanvas) => {
    if (d.keypoints.length < 4) return null;
    const k = d.keypoints.map(toCanvas);
    return { points: k.slice(0, 4), value: { eyes: midpoint(k[0], k[1]), nose: k[2], mouth: k[3], ears: k.length >= 6 ? [k[4], k[5]] : null } };
  });
  const poses = !poseLandmarker ? [] : detectEverywhere(sources, W, H, (src) => poseLandmarker.detect(src).landmarks || [], (lm, toCanvas) => {
    if ([0, 2, 5, 9, 10].some((i) => (lm[i].visibility ?? 1) < 0.6)) return null;
    const p = (i) => toCanvas(lm[i]);
    return { points: [p(0), p(2), p(5), p(9), p(10)], value: { eyes: midpoint(p(2), p(5)), nose: p(0), mouth: midpoint(p(9), p(10)), ears: [p(7), p(8)] } };
  });
  return [...boxes, ...poses];
}

// Try the mesh model again on an enlarged crop around a face it missed.
function meshOnCrop(faceLandmarker, canvas, centre, size) {
  const side = Math.max(32, Math.round(size));
  const x0 = Math.round(centre.x - side / 2), y0 = Math.round(centre.y - side / 2);
  const crop = scratch("mesh-crop", 512, 512);
  const cctx = context(crop);
  cctx.fillStyle = "#777";
  cctx.fillRect(0, 0, 512, 512);
  cctx.drawImage(canvas, x0, y0, side, side, 0, 0, 512, 512);
  const lm = faceLandmarker.detect(crop).faceLandmarks?.[0];
  if (!lm) return null;
  // Re-express the landmarks in whole-image coordinates.
  return lm.map((p) => ({ x: (x0 + p.x * side) / canvas.width, y: (y0 + p.y * side) / canvas.height }));
}

// The mesh model degrades badly past a three-quarter view.
const MESH_TURN_LIMIT = 0.62;

// Every photographic face we can find, with the best geometry available.
function findPhotoFaces({ faceLandmarker, faceDetector, poseLandmarker }, canvas, mask) {
  const w = canvas.width, h = canvas.height;
  const sources = searchSources(canvas);
  const sparse = sparseFaces(faceDetector, poseLandmarker, sources, w, h);
  const centreOf = (k) => midpoint(k.eyes, k.mouth);
  const sizeOf = (k) => dist(k.eyes, k.mouth);
  const faces = [];
  // Already covered by a face we have, or a much smaller "face" found on
  // part of a bigger one (an ear, a nostril, an earring).
  const taken = (point, reach) => faces.some((f) => dist(f.centre, point) < Math.max(f.reach, reach) ||
    (reach < f.reach * 0.5 && dist(f.centre, point) < f.reach * 2.2));
  const push = (face, keys) => {
    face.centre = centreOf(keys);
    face.reach = sizeOf(keys) * 1.6;
    if (!taken(face.centre, face.reach)) faces.push(face);
  };

  const meshes = detectEverywhere(sources, w, h, (src) => faceLandmarker.detect(src).faceLandmarks || [], (lm, toCanvas) => {
    const points = lm.map(toCanvas);
    // Stored normalised to the whole canvas, as the mesh code expects.
    return { points: [points[234], points[454], points[10], points[152]], value: points.map((p) => ({ x: p.x / w, y: p.y / h })) };
  });
  for (const tile of sources) if (tile.own) release(tile.source);
  for (const lm of meshes) {
    const mesh = faceFromLandmarks(lm, w, h);
    const shape = mesh.faceW / mesh.faceH;
    const broken = shape < 0.5 || shape > 1.25; // a collapsed mesh, typical of a profile
    // Keypoints from the other detectors that describe this same face.
    const match = sparse.find((k) => dist(centreOf(k), centreOf(mesh.keys)) < Math.max(sizeOf(k), sizeOf(mesh.keys)) * 0.9);
    const turned = match ? faceFromKeypoints(match) : null;
    if (turned && Math.abs(turned.turn) > MESH_TURN_LIMIT && (broken || Math.abs(mesh.turn) > 0.4)) push(turned, match);
    else if (broken || Math.abs(mesh.turn) > 0.9) push(faceFromKeypoints(mesh.keys) || mesh, mesh.keys);
    else push(mesh, mesh.keys);
  }
  for (const keys of sparse) {
    if (taken(centreOf(keys), sizeOf(keys) * 1.6)) continue;
    const viaKeys = faceFromKeypoints(keys);
    if (!viaKeys) continue;
    // A small or distant face: the mesh often succeeds on an enlarged crop.
    let face = viaKeys, confirmed = false;
    if (Math.abs(viaKeys.turn) < MESH_TURN_LIMIT) {
      const lm = meshOnCrop(faceLandmarker, canvas, centreOf(keys), sizeOf(keys) * 6);
      const mesh = lm && faceFromLandmarks(lm, w, h);
      if (mesh && Math.abs(mesh.turn) < MESH_TURN_LIMIT && dist(centreOf(mesh.keys), centreOf(keys)) < sizeOf(keys)) {
        face = mesh;
        confirmed = true;
      }
    }
    // Keypoints alone can be imagined (a hand, a pattern on a wall): unless
    // the mesh confirmed them they must sit on what the segmenter calls a face.
    if (!confirmed) {
      const onFace = (p) => classAt(mask, Math.round(p.x), Math.round(p.y)) === CLASS_FACE_SKIN;
      if (!onFace(keys.mouth) && !onFace(keys.eyes) && !onFace(midpoint(keys.eyes, keys.mouth))) continue;
    }
    push(face, keys);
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
function hairTone(pixels, w, h, mask, face) {
  const lab = new Float32Array(3);
  const samples = [];
  const x0 = Math.max(0, Math.floor(face.chin.x - face.faceW * 1.4)), x1 = Math.min(w, Math.ceil(face.chin.x + face.faceW * 1.4));
  const y0 = Math.max(0, Math.floor(face.chin.y - face.faceH * 1.8)), y1 = Math.min(h, Math.ceil(face.chin.y + face.faceH * 0.6));
  const step = Math.max(1, Math.round(Math.sqrt(((x1 - x0) * (y1 - y0)) / 40000)));
  for (let y = y0; y < y1; y += step) {
    for (let x = x0; x < x1; x += step) {
      if (classAt(mask, x, y) !== CLASS_HAIR) continue;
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

// With several people in the picture, each one's clothes are recoloured on
// their own, so everybody's main colour turns green rather than only the
// most common colour overall. Clothes belong to the nearest face above them.
function recolourEachPerson(ctx, w, h, faces, alphaFor, isPerson) {
  if (faces.length === 1) {
    const a = alphaFor(faces[0]);
    return recolourClothes(ctx, w, h, a.alpha, a.options);
  }
  // Ownership spreads outwards from each face through the people
  // themselves, so separate figures never share clothes and touching
  // figures split where their spreading fronts meet.
  const CELL = 4;
  const gw = Math.ceil(w / CELL), gh = Math.ceil(h / CELL);
  const owner = new Int8Array(gw * gh).fill(-1);
  let front = [];
  faces.forEach((face, f) => {
    const gx = Math.max(0, Math.min(gw - 1, Math.round(face.chin.x / CELL)));
    const gy = Math.max(0, Math.min(gh - 1, Math.round(face.chin.y / CELL)));
    const r = Math.max(1, Math.round((face.faceW * 0.2) / CELL));
    for (let y = Math.max(0, gy - r); y <= Math.min(gh - 1, gy + r); y++) {
      for (let x = Math.max(0, gx - r); x <= Math.min(gw - 1, gx + r); x++) {
        if (owner[y * gw + x] < 0) { owner[y * gw + x] = f; front.push(y * gw + x); }
      }
    }
  });
  while (front.length) {
    const next = [];
    for (const k of front) {
      const x = k % gw, y = (k / gw) | 0;
      for (const [nx, ny] of [[x + 1, y], [x - 1, y], [x, y + 1], [x, y - 1]]) {
        if (nx < 0 || ny < 0 || nx >= gw || ny >= gh) continue;
        const nk = ny * gw + nx;
        if (owner[nk] >= 0 || !isPerson(Math.min(w - 1, nx * CELL + 2), Math.min(h - 1, ny * CELL + 2))) continue;
        owner[nk] = owner[k];
        next.push(nk);
      }
    }
    front = next;
  }
  // Anything the spreading did not reach goes to the nearest face above it.
  for (let gy = 0; gy < gh; gy++) {
    for (let gx = 0; gx < gw; gx++) {
      if (owner[gy * gw + gx] >= 0) continue;
      const x = gx * CELL + CELL / 2, y = gy * CELL + CELL / 2;
      let best = 0, bestCost = Infinity;
      for (let f = 0; f < faces.length; f++) {
        const dx = Math.abs(x - faces[f].chin.x), dy = y - faces[f].chin.y;
        const cost = (dx + (dy >= 0 ? dy * 0.35 : -dy * 3)) / faces[f].faceW;
        if (cost < bestCost) { bestCost = cost; best = f; }
      }
      owner[gy * gw + gx] = best;
    }
  }
  let any = false;
  for (let f = 0; f < faces.length; f++) {
    const { alpha, options } = alphaFor(faces[f]);
    const own = new Float32Array(alpha.length);
    for (let y = 0; y < h; y++) {
      const row = ((y / CELL) | 0) * gw;
      for (let x = 0; x < w; x++) if (owner[row + ((x / CELL) | 0)] === f) own[y * w + x] = alpha[y * w + x];
    }
    any = recolourClothes(ctx, w, h, own, options) || any;
  }
  return any;
}

// Keypoint geometry on a side-on face can land in front of the face. Slide
// it back until the chin sits on the person.
function snapToPerson(face, mask, w, h) {
  if (!face.turn || Math.abs(face.turn) < 0.5 || !face.hangFrom) return;
  const onPerson = (p) => classAt(mask, Math.round(p.x), Math.round(p.y)) !== CLASS_BACKGROUND;
  const back = { x: -face.right.x * Math.sign(face.turn), y: -face.right.y * Math.sign(face.turn) };
  const step = face.faceW * 0.02;
  let moved = 0;
  const probe = { x: face.chin.x - face.down.x * step * 2, y: face.chin.y - face.down.y * step * 2 };
  while (moved < face.faceW * 0.45 && !onPerson({ x: probe.x + back.x * moved, y: probe.y + back.y * moved })) moved += step;
  if (!moved || moved >= face.faceW * 0.45) return;
  moved += step * 2;
  const shift = (p) => { p.x += back.x * moved; p.y += back.y * moved; };
  for (const key of ["chin", "noseBase", "lipTop", "lipBottom", "mouthL", "mouthR", "hangFrom"]) shift(face[key]);
  face.jaw.forEach(shift);
}

// Draws the detected face geometry when the page is opened with ?debug.
function drawDebug(ctx, face) {
  const dot = (p, colour) => { ctx.fillStyle = colour; ctx.fillRect(p.x - 3, p.y - 3, 7, 7); };
  ctx.strokeStyle = "red";
  ctx.lineWidth = 2;
  ctx.beginPath();
  face.jaw.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
  ctx.stroke();
  dot(face.chin, "blue");
  dot(face.mouthL, "yellow");
  dot(face.mouthR, "yellow");
  dot(face.lipTop, "magenta");
  dot(face.lipBottom, "magenta");
  dot(face.noseBase, "cyan");
}
const DEBUG = new URLSearchParams(location.search).has("debug");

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
const MAX_FACES = 8;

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
  const photoCandidates = findPhotoFaces(models, beforeCanvas, mask);
  setStatus("Checking for drawn characters", "busy");
  await nextPaint();
  // Each face is judged on its own: drawing or photograph. Both detectors
  // fire on both kinds of picture, so the style decides who handles it.
  // The drawing models are heavy; if this device cannot run them the photo
  // path still does its job.
  let photoFaces = [], drawnFaces = [], subject = null, lab = null, drawingError = null;
  const debug = (window.__guanYuDebug = {});
  try {
    const drawnCandidates = await detectAnimeFaces(beforeCanvas);
    const overlaps = (box, p) => Math.abs(p.x - box.cx) < box.w * 0.6 && Math.abs(p.y - box.cy) < box.h * 0.6;
    const drawnBoxes = [];
    for (const box of drawnCandidates.slice(0, MAX_FACES)) {
      if ((await drawnProbability(beforeCanvas, box)) > 0.5) drawnBoxes.push(box);
    }
    const kept = [];
    for (const face of photoCandidates) {
      if (drawnBoxes.some((box) => overlaps(box, face.centre))) continue;
      // A "photo" face in a drawing that the drawing detector did not confirm
      // is usually a false alarm.
      if (drawnBoxes.length && (await drawnProbability(beforeCanvas, face.box)) > 0.5) continue;
      kept.push(face);
    }
    if (drawnBoxes.length) {
      lab = weightedLab(original, w * h);
      subject = await subjectMask(beforeCanvas, drawnBoxes, original, lab);
      for (const box of drawnBoxes) {
        const marks = await faceLandmarks(beforeCanvas, box);
        const meshPoints = meshOnCrop(models.faceLandmarker, beforeCanvas, { x: box.cx, y: box.cy }, Math.max(box.w, box.h) * 2.2);
        const mesh = meshPoints ? faceFromLandmarks(meshPoints, w, h) : null;
        const face = analyseFace(original, lab, w, h, subject, box, drawnBoxes.filter((o) => o !== box), marks, mesh);
        if (face) drawnFaces.push(face);
      }
    }
    photoFaces = kept;
    debug.drawn = drawnBoxes.length;
  } catch (err) {
    console.warn(err);
    drawingError = err;
    photoFaces = [...photoCandidates];
    drawnFaces = [];
    subject = null;
  }
  if (SMALL_DEVICE) await releaseDrawingModels();
  photoFaces.splice(MAX_FACES);
  debug.photo = photoFaces.length;

  if (!photoFaces.length && !drawnFaces.length) {
    const guess = faceFromMask(mask, w, h);
    if (guess) photoFaces.push(guess);
  }
  let subjectPixels = 0;
  for (let i = 0; i < mask.data.length; i++) if (mask.data[i] !== CLASS_BACKGROUND) subjectPixels++;
  if (!photoFaces.length && !drawnFaces.length && subjectPixels / mask.data.length < 0.04) return { ok: false, drawingError };
  debug.drawnFaces = drawnFaces.length;

  // Clothes: each person's own main colour turns green.
  const faces = [...photoFaces, ...drawnFaces];
  let recoloured = false;
  // In a group the segmenter is far more accurate on one person at a time.
  const ownMask = (face) => {
    if (photoFaces.length < 2) return mask;
    if (!face.personMask) face.personMask = segment(segmenter, beforeCanvas, personArea(face, w, h));
    return face.personMask;
  };
  photoFaces.forEach(ownMask);
  const photoClothes = { alpha: classAlpha(mask, CLASS_CLOTHES, w, h) };
  if (faces.length) {
    recoloured = recolourEachPerson(ctx, w, h, faces, (face) => (face.anime
      ? { alpha: clothesAlpha(lab, w, h, subject, face, drawnFaces), options: { protectInk: true } }
      : { alpha: classAlpha(ownMask(face), CLASS_CLOTHES, w, h) }), (x, y) => {
      if (subject && subject[y * w + x] > 0.5) return true;
      if (classAt(mask, x, y) > CLASS_BACKGROUND) return true;
      return photoFaces.some((f) => f.personMask && classAt(f.personMask, x, y) > CLASS_BACKGROUND);
    });
  } else {
    recoloured = recolourClothes(ctx, w, h, photoClothes.alpha);
  }

  // Beards: far (small) faces first so nearer beards overlap them.
  photoFaces.forEach((face) => snapToPerson(face, ownMask(face), w, h));
  faces.sort((a, b) => a.faceW - b.faceW);
  faces.forEach((face, i) => {
    if (!face.anime) {
      const tone = hairTone(original, w, h, ownMask(face), face);
      if (tone) face.tone = tone;
      if (face.cheekL) face.light = lightDirection(original, w, h, face);
    }
    if (DEBUG) drawDebug(ctx, face);
    else drawBeard(ctx, face, 1800 + i * 97 + Math.round(face.faceW));
  });

  return { ok: true, recoloured, bearded: faces.length, drawingError };
}

function describe(err) {
  const text = String((err && (err.message || err.name)) || err || "unknown error");
  return text.length > 160 ? text.slice(0, 160) + "…" : text;
}

async function handleFile(file) {
  if (busy || !file) return;
  if (file.type && !file.type.startsWith("image/")) {
    setStatus("That file is not an image. Try a JPG, PNG or WebP.", "error");
    return;
  }
  busy = true;
  resultEl.hidden = true;
  actionsEl.hidden = true;
  try {
    const outcome = await guanYuify(file);
    const drawingNote = outcome.drawingError
      ? ` Drawn characters could not be checked on this device (${describe(outcome.drawingError)}).`
      : "";
    if (!outcome.ok) {
      setStatus("No person or character found in that image. Try one where they are larger and clearly visible." + drawingNote, "error");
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
    setStatus((notes.length ? `Done, but ${notes.join(" and ")}.` : "Done. Behold the God of War.") + drawingNote);
    resultEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (err) {
    console.error(err);
    // The detail is shown so a failure on someone's device can be reported.
    setStatus(`Something went wrong while processing that image. Reload the page and try again. (Detail: ${describe(err)})`, "error");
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
