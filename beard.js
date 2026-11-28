// Beard rendering. Two styles share one layout: a photographic beard built
// from thousands of shaded hairs, and a cel-shaded beard built from inked
// locks for drawn characters.

import { scratch, context } from "./canvas.js";

export const add = (p, v, s = 1) => ({ x: p.x + v.x * s, y: p.y + v.y * s });
export const lerp = (p, q, t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t });
export const dist = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

// Deterministic PRNG so the same image always gets the same beard.
export function mulberry32(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pointAlong(points, t) {
  const lengths = [0];
  for (let i = 1; i < points.length; i++) lengths.push(lengths[i - 1] + dist(points[i - 1], points[i]));
  const target = clamp01(t) * lengths[lengths.length - 1];
  for (let i = 1; i < points.length; i++) {
    if (target <= lengths[i]) {
      const span = lengths[i] - lengths[i - 1] || 1;
      return lerp(points[i - 1], points[i], (target - lengths[i - 1]) / span);
    }
  }
  return points[points.length - 1];
}

function bezierPoint(p0, p1, p2, p3, u) {
  const v = 1 - u;
  const a = v * v * v, b = 3 * v * v * u, c = 3 * v * u * u, d = u * u * u;
  return { x: a * p0.x + b * p1.x + c * p2.x + d * p3.x, y: a * p0.y + b * p1.y + c * p2.y + d * p3.y };
}

// Shared layout: where the beard is rooted and where its locks hang.
function layout(face, rand, lockCount) {
  const { right, down, faceW, faceH, chin, jaw } = face;
  const length = face.beardLength || faceH * 1.7;
  const jawL = jaw[0], jawR = jaw[jaw.length - 1];

  // Upper edge of the beard: from each jaw corner, across the lower cheek,
  // in under the mouth corners and beneath the lower lip.
  const underLip = add(face.lipBottom, down, faceH * 0.035);
  // (The padding beside the mouth shrinks on the far side of a turned head.)
  const mouthMid = lerp(face.mouthL, face.mouthR, 0.5);
  const padL = Math.min(faceW * 0.06, dist(face.mouthL, mouthMid) * 0.6);
  const padR = Math.min(faceW * 0.06, dist(face.mouthR, mouthMid) * 0.6);
  const underL = add(add(face.mouthL, down, faceH * 0.09), right, -padL);
  const underR = add(add(face.mouthR, down, faceH * 0.09), right, padR);
  const cheekL = add(lerp(jawL, underL, 0.5), down, faceH * 0.035);
  const cheekR = add(lerp(jawR, underR, 0.5), down, faceH * 0.035);
  const hairline = [jawL, cheekL, underL, underLip, underR, cheekR, jawR];

  // Hair leaves the face along the face's own axis but hangs under gravity,
  // so a tilted or turned head still gets a beard that falls straight down.
  const fx = down.x * 0.3, fy = down.y * 0.3 + 0.7;
  const fl = Math.hypot(fx, fy) || 1;
  const fall = { x: fx / fl, y: fy / fl };
  const across = { x: fall.y, y: -fall.x };
  const anchor = face.hangFrom || chin;
  const spread = face.spread || faceW;

  const locks = [];
  for (let i = 0; i < lockCount; i++) {
    const t = (i + 0.5 + (rand() - 0.5) * 0.4) / lockCount;
    const side = 2 * t - 1;
    const reach = length * (1 - 0.42 * Math.abs(side) ** 1.5) * (0.72 + 0.28 * rand());
    const sway = (rand() - 0.5) * spread * 0.12;
    locks.push({
      t, side, reach, sway,
      tip: add(add(anchor, fall, reach), across, side * spread * 0.15 + sway),
      mid: add(add(anchor, fall, reach * 0.5), across, side * spread * 0.34 - sway * 0.5),
      sheenAt: 0.14 + rand() * 0.16,
      // Each lock has its own gentle wave, shared by all of its hairs.
      waveSize: faceW * (0.012 + rand() * 0.02),
      waveCount: 1.6 + rand() * 1.8,
      wavePhase: rand() * Math.PI * 2,
    });
  }
  return { length, hairline, locks, fall, across };
}

// ---------------------------------------------------------------------------
// Photographic beard
// ---------------------------------------------------------------------------

function strokeShadedHair(ctx, pts, width, alpha, shade, rootFade) {
  const n = pts.length - 1;
  for (let i = 0; i < n; i++) {
    const u = (i + 0.5) / n;
    let a = alpha;
    if (rootFade && u < rootFade) a *= u / rootFade;
    if (u > 0.7) a *= (1 - u) / 0.3;
    if (a < 0.02) continue;
    ctx.strokeStyle = shade(u, a);
    ctx.lineWidth = width * (1 - 0.55 * u);
    ctx.beginPath();
    ctx.moveTo(pts[i].x, pts[i].y);
    ctx.lineTo(pts[i + 1].x, pts[i + 1].y);
    ctx.stroke();
  }
}

function drawPhotoBeard(target, face, seed) {
  const rand = mulberry32(seed);
  const { right, down, faceW, faceH, chin, jaw } = face;
  const { hairline, locks, fall, across } = layout(face, rand, 11);
  const dark = face.tone?.dark || [14, 12, 11];
  const light = face.tone?.light || [92, 84, 76];
  const lightSide = face.light?.side || 0;
  const colour = (m, a) => {
    m = clamp01(m);
    return `rgba(${(dark[0] + (light[0] - dark[0]) * m) | 0}, ${(dark[1] + (light[1] - dark[1]) * m) | 0}, ${(dark[2] + (light[2] - dark[2]) * m) | 0}, ${a})`;
  };

  const layer = scratch("beard-layer", target.canvas.width, target.canvas.height);
  const ctx = context(layer);
  ctx.clearRect(0, 0, layer.width, layer.height);
  ctx.lineCap = "butt";
  ctx.lineJoin = "round";

  // One hair: rooted between the hairline and the jaw, gathered into a lock.
  const SEGMENTS = 26;
  const hair = (t, depth, spread, cut) => {
    let index = Math.min(locks.length - 1, Math.floor(t * locks.length));
    if (rand() < 0.28) index = Math.max(0, Math.min(locks.length - 1, index + (rand() < 0.5 ? -1 : 1)));
    const lock = locks[index];
    const side = 2 * t - 1;
    const jitter = () => (rand() - 0.5) * faceW * spread;
    const start = lerp(pointAlong(hairline, t), pointAlong(jaw, t), depth);
    const leave = lerp(down, fall, 0.5);
    const c1 = add(add(start, leave, faceH * (0.22 + 0.1 * rand())), across, side * faceW * 0.04 + jitter() * 0.4);
    const c2 = add(add(lock.mid, across, jitter()), fall, jitter());
    const end = add(add(lock.tip, across, jitter() * 0.8), fall, jitter() * 1.5);
    const pts = [];
    const phase = lock.wavePhase + (rand() - 0.5) * 1.1;
    const frizz = faceW * 0.004 * rand(), frizzPhase = rand() * 6.3, frizzCount = 5 + rand() * 6;
    const loose = 0.7 + rand() * 0.6;
    for (let i = 0; i <= SEGMENTS; i++) {
      const s = (i / SEGMENTS) * cut;
      const grow = Math.min(1, s / 0.22) * (0.55 + 0.9 * s); // straight at the root, wavier further down
      const sideways =
        lock.waveSize * loose * grow * Math.sin(s * lock.waveCount * 6.283 + phase) +
        frizz * grow * Math.sin(s * frizzCount * 6.283 + frizzPhase);
      pts.push(add(bezierPoint(start, c1, c2, end, s), across, sideways));
    }
    const lockOffset = Math.max(-1, Math.min(1, (t - lock.t) * locks.length * 1.6));
    return { pts, lock, side, lockOffset, cut };
  };

  // 1. Dense dark under-mass so skin and collar never show through.
  for (let i = 0; i <= 220; i++) {
    const h = hair(i / 220, rand(), 0.05, 0.8 + rand() * 0.12);
    strokeShadedHair(ctx, h.pts, faceW * 0.03, 0.9, (u, a) => colour(0.02, a), 0.12);
  }

  // 2. Individual hairs: shaded by where they sit in the beard and the lock,
  //    with a soft sheen band where the beard bulges below the chin.
  const hairCount = 2600;
  for (let i = 0; i < hairCount; i++) {
    const front = i / hairCount; // later hairs sit on top and are lighter
    const h = hair(rand(), rand() ** 1.3, 0.045, 1 - 0.45 * rand() ** 2.2);
    const volume = 0.5 + 0.5 * Math.cos(Math.max(-1, Math.min(1, h.side - 0.4 * lightSide)) * 1.45);
    const inLock = 0.45 + 0.55 * (1 - h.lockOffset * h.lockOffset);
    const own = 0.55 + rand() * 0.9;
    const glossy = rand() < 0.3 ? 0.55 + rand() * 0.45 : 0.08 + rand() * 0.2;
    const sheenAt = h.lock.sheenAt + (rand() - 0.5) * 0.05;
    const body = (0.1 + 0.3 * front) * volume * inLock * own;
    const shade = (u, a) => {
      const s = u * h.cut;
      // Light catches the crest of each wave, strongest on the bulge below the chin.
      const crest = 0.5 + 0.5 * Math.cos(s * h.lock.waveCount * 6.283 + h.lock.wavePhase + 1.1);
      const sheen =
        glossy * (0.75 * Math.exp(-(((s - sheenAt) / 0.085) ** 2)) + 0.5 * crest * crest * Math.min(1, s / 0.2) * (1 - 0.5 * s));
      return colour(body + sheen * volume * (0.35 + 0.65 * inLock), a);
    };
    strokeShadedHair(ctx, h.pts, faceW * (0.0022 + rand() * 0.004), 0.55 + 0.4 * rand(), shade, 0.07);
  }

  // 3. A few stray hairs that leave the locks soften the silhouette.
  for (let i = 0; i < 90; i++) {
    const h = hair(rand(), rand(), 0.16, 0.5 + rand() * 0.5);
    strokeShadedHair(ctx, h.pts, faceW * 0.0022, 0.3 + rand() * 0.25, (u, a) => colour(0.12 + rand() * 0.1, a), 0.1);
  }

  // 4. Short hairs around the upper edge so the beard grows out of the skin
  //    instead of ending in a line.
  const shortHair = (root, dir, len, alpha) => {
    const bend = (rand() - 0.5) * 0.5;
    const tip = add(add(root, dir, len), { x: -dir.y, y: dir.x }, len * bend);
    const m = 0.04 + rand() * 0.2;
    const grad = ctx.createLinearGradient(root.x, root.y, tip.x, tip.y);
    grad.addColorStop(0, colour(m, 0));
    grad.addColorStop(0.3, colour(m, alpha));
    grad.addColorStop(1, colour(m, alpha * 0.4));
    ctx.strokeStyle = grad;
    ctx.lineWidth = faceW * (0.0022 + rand() * 0.003);
    ctx.beginPath();
    ctx.moveTo(root.x, root.y);
    ctx.quadraticCurveTo(root.x + dir.x * len * 0.5, root.y + dir.y * len * 0.5, tip.x, tip.y);
    ctx.stroke();
  };
  for (let i = 0; i < 1500; i++) {
    const t = rand();
    const side = 2 * t - 1;
    const rise = rand() ** 1.6; // most hairs near the edge, a few higher up
    const root = add(pointAlong(hairline, t), down, faceH * (0.05 - 0.085 * rise));
    const dir = { x: (down.x + fall.x) / 2 + right.x * side * 0.3, y: (down.y + fall.y) / 2 + right.y * side * 0.3 };
    shortHair(root, dir, faceH * (0.035 + rand() * 0.07), (0.75 - 0.5 * rise) * (0.5 + 0.5 * rand()));
  }
  for (const burn of [face.sideburnL, face.sideburnR]) {
    if (!burn) continue;
    for (let i = 0; i < 260; i++) {
      const along = rand();
      const root = add(pointAlong(burn, along), right, (rand() - 0.5) * faceW * 0.035);
      shortHair(root, down, faceH * (0.03 + rand() * 0.05), (0.25 + 0.5 * along) * (0.5 + 0.5 * rand()));
    }
  }

  // 5. Moustache: short hairs combed outwards over the upper lip, and a long
  //    tail on each side drooping past the mouth corner.
  for (const dir of face.moustacheSides || [-1, 1]) {
    const corner = dir < 0 ? face.mouthL : face.mouthR;
    const lipEdge = add(corner, down, -faceH * 0.03);
    for (let i = 0; i < 420; i++) {
      const across = rand() ** 0.8 * 1.08;
      const height = 0.12 + rand() * 0.83;
      const root = lerp(lerp(face.noseBase, face.lipTop, height), lipEdge, across);
      const angle = (0.35 + 1.0 * Math.min(1, across)) * (0.8 + 0.4 * rand());
      const d = {
        x: right.x * dir * Math.cos(angle) + down.x * Math.sin(angle),
        y: right.y * dir * Math.cos(angle) + down.y * Math.sin(angle),
      };
      shortHair(root, d, Math.min(faceW * 0.11, dist(face.mouthL, face.mouthR) * 0.55) * (0.5 + rand() * 0.6), 0.55 + 0.4 * rand());
    }
    const tip = add(add(corner, right, dir * faceW * 0.08), fall, faceH * 0.72);
    for (let i = 0; i < 230; i++) {
      const across = 0.3 + rand() * 0.78;
      const jitter = (scale) => (rand() - 0.5) * faceW * scale;
      const start = lerp(lerp(face.noseBase, face.lipTop, 0.3 + rand() * 0.65), lipEdge, across);
      const c1 = add(add(corner, right, dir * faceW * 0.06 + jitter(0.03)), down, faceH * 0.02 + jitter(0.03));
      const c2 = add(add(corner, right, dir * faceW * 0.13 + jitter(0.04)), fall, faceH * 0.36 + jitter(0.05));
      const end = add(add(tip, right, jitter(0.05)), fall, jitter(0.12));
      const cut = 1 - 0.5 * rand() ** 2;
      const pts = [];
      for (let k = 0; k <= SEGMENTS; k++) pts.push(bezierPoint(start, c1, c2, end, (k / SEGMENTS) * cut));
      const own = 0.06 + rand() * 0.22;
      const glossy = rand() < 0.3 ? 0.3 + rand() * 0.4 : 0.05;
      const shade = (u, a) => colour(own + glossy * Math.exp(-(((u * cut - 0.3) / 0.12) ** 2)), a);
      strokeShadedHair(ctx, pts, faceW * (0.0025 + rand() * 0.004), 0.6 + 0.35 * rand(), shade, 0.05);
    }
  }

  // Composite: soften slightly to match photographic sharpness and cast a
  // gentle shadow on whatever is behind the beard.
  target.save();
  const soften = faceW / 520;
  if ("filter" in target && soften > 0.25) target.filter = `blur(${Math.min(1.6, soften).toFixed(2)}px)`;
  target.shadowColor = "rgba(0, 0, 0, 0.38)";
  target.shadowBlur = faceW * 0.05;
  target.shadowOffsetX = -lightSide * faceW * 0.015;
  target.shadowOffsetY = faceW * 0.02;
  target.drawImage(layer, 0, 0);
  target.restore();
}

// ---------------------------------------------------------------------------
// Cel-shaded beard for drawn characters
// ---------------------------------------------------------------------------

// A tapered ribbon of hair along a cubic curve: filled, inked along both
// edges (not across the root, so it grows out of the face), with a few inner
// lines and a highlight.
function inkLock(ctx, tone, lineWidth, curve, widthAt, rand, { lines = 2, shine = true, outline = "both" } = {}) {
  const N = 28;
  const centre = [], left = [], right = [];
  for (let i = 0; i <= N; i++) centre.push(bezierPoint(curve[0], curve[1], curve[2], curve[3], i / N));
  for (let i = 0; i <= N; i++) {
    const a = centre[Math.max(0, i - 1)], b = centre[Math.min(N, i + 1)];
    const len = dist(a, b) || 1;
    const n = { x: -(b.y - a.y) / len, y: (b.x - a.x) / len };
    const half = widthAt(i / N) / 2;
    left.push(add(centre[i], n, half));
    right.push(add(centre[i], n, -half));
  }
  const trace = (pts, move) => {
    if (move) ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = move ? 1 : 0; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
  };
  ctx.beginPath();
  trace(left, true);
  trace([...right].reverse(), false);
  ctx.closePath();
  ctx.fillStyle = tone.base;
  ctx.fill();

  const along = (offset, from, to) => {
    const pts = [];
    for (let i = Math.round(from * N); i <= Math.round(to * N); i++) pts.push(lerp(left[i], right[i], 0.5 + offset));
    return pts;
  };
  if (shine) {
    // A sliver of light down one side of the lock.
    const from = 0.1 + rand() * 0.1, to = from + 0.36 + rand() * 0.18;
    const outer = along(-0.26, from, to), inner = along(-0.04, from, to);
    ctx.beginPath();
    ctx.moveTo(outer[0].x, outer[0].y);
    const mid = outer.length >> 1;
    ctx.quadraticCurveTo(outer[mid].x, outer[mid].y, outer[outer.length - 1].x, outer[outer.length - 1].y);
    ctx.quadraticCurveTo(inner[mid].x, inner[mid].y, outer[0].x, outer[0].y);
    ctx.fillStyle = tone.light;
    ctx.fill();
  }
  // Strand lines inside the lock. Line-less art gets them too, as thin
  // lighter strokes, so the beard still reads as hair.
  const fine = lineWidth || Math.max(1, dist(centre[0], centre[N]) * 0.006);
  ctx.strokeStyle = tone.strand || tone.light;
  ctx.lineWidth = fine * 0.7;
  for (let k = 0; k < lines; k++) {
    const offset = lines === 1 ? 0.12 : -0.3 + (0.6 * (k + 0.5 + (rand() - 0.5) * 0.4)) / lines + 0.1;
    ctx.beginPath();
    trace(along(offset, 0.04 + rand() * 0.08, 0.5 + rand() * 0.35), true);
    ctx.stroke();
  }
  // Edges of the lock: lighter where it lies over the rest of the beard,
  // then the drawing's own ink along the outside.
  ctx.lineWidth = fine * 0.8;
  for (const edge of [left, right]) {
    ctx.beginPath();
    trace(edge, true);
    ctx.stroke();
  }
  if (!lineWidth || !outline) return;
  ctx.strokeStyle = tone.line;
  ctx.lineWidth = lineWidth;
  for (const edge of outline === "both" ? [left, right] : [outline < 0 ? left : right]) {
    ctx.beginPath();
    trace(edge.slice(Math.round(N * 0.12)), true);
    ctx.stroke();
  }
}

// Beard for a drawn character. It grows from the character's actual jaw
// line: a band of hair hugging the jaw from cheek to cheek, closed in under
// the mouth, with long locks flowing down from it and two moustache
// whiskers. Inked with the drawing's own line weight (or none, for
// line-less art).
function drawAnimeBeard(ctx, face, seed) {
  const rand = mulberry32(seed);
  const { right, down, faceW, faceH, chin, jaw } = face;
  const tone = face.tone || { base: "#1c1b20", light: "#4a4954", line: "#09090b" };
  const lineWidth = face.lineWidth ?? Math.max(1.2, faceW * 0.011);
  const length = face.beardLength || faceH * 1.5;
  const hang = (p, sideways, drop) => ({ x: p.x + sideways, y: p.y + drop });
  const taper = (u, power) => Math.max(0, 1 - u ** power);
  const sides = face.moustacheSides || [-1, 1];

  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  // Where the beard meets the skin: from low on each cheek, in under the
  // mouth corners and beneath the lower lip.
  const FROM = 0.15, TO = 0.85;
  const mouthMid = lerp(face.mouthL, face.mouthR, 0.5);
  const lipGap = Math.max(faceH * 0.02, dist(face.lipBottom, chin));
  const underLip = add(face.lipBottom, down, lipGap * 0.28);
  const pad = faceW * 0.05;
  const underL = add(add(face.mouthL, right, -pad), down, lipGap * 0.42 + dist(face.lipBottom, mouthMid) * 0.5);
  const underR = add(add(face.mouthR, right, pad), down, lipGap * 0.42 + dist(face.lipBottom, mouthMid) * 0.5);
  const startL = pointAlong(jaw, FROM), startR = pointAlong(jaw, TO);
  const cheekL = lerp(lerp(startL, underL, 0.5), pointAlong(jaw, 0.25), 0.35);
  const cheekR = lerp(lerp(startR, underR, 0.5), pointAlong(jaw, 0.75), 0.35);
  const skinEdge = [startL, cheekL, underL, underLip, underR, cheekR, startR];

  // The band along the jaw, pushed slightly past the face outline so the
  // outline itself is covered.
  const outwards = (t) => {
    const p = pointAlong(jaw, t);
    const mid = lerp(startL, startR, 0.5);
    const n = { x: p.x - mid.x, y: p.y - (mid.y - faceH * 0.1) };
    const nl = Math.hypot(n.x, n.y) || 1;
    return add(p, { x: n.x / nl, y: n.y / nl }, faceW * 0.02 + lineWidth);
  };
  const smooth = (pts, first) => {
    if (first) ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length - 1; i++) {
      const next = lerp(pts[i], pts[i + 1], 0.5);
      ctx.quadraticCurveTo(pts[i].x, pts[i].y, next.x, next.y);
    }
    ctx.lineTo(pts[pts.length - 1].x, pts[pts.length - 1].y);
  };
  ctx.beginPath();
  smooth(skinEdge, true);
  for (let k = 0; k <= 16; k++) {
    const p = outwards(TO + ((FROM - TO) * k) / 16);
    ctx.lineTo(p.x, p.y);
  }
  ctx.closePath();
  ctx.fillStyle = tone.base;
  ctx.fill();

  // Locks flowing down from the band. Outer ones first and shorter, the
  // middle one last and longest, each overlapping its neighbours.
  const LOCKS = 5;
  const order = [0, 4, 1, 3, 2];
  const reachOf = [0.5, 0.78, 1, 0.78, 0.5];
  for (const i of order) {
    const t = FROM + ((TO - FROM) * (i + 0.5)) / LOCKS;
    const side = (i - 2) / 2; // -1 .. 1
    const a = pointAlong(jaw, t - (TO - FROM) / LOCKS / 2), b = pointAlong(jaw, t + (TO - FROM) / LOCKS / 2);
    const rootWidth = Math.max(faceW * 0.1, dist(a, b) * (i === 2 ? 1.5 : 1.25));
    const onJaw = pointAlong(jaw, t);
    const root = lerp(onJaw, pointAlong(skinEdge, t < 0.5 ? (t - FROM) / (TO - FROM) : (t - FROM) / (TO - FROM)), 0.45);
    const len = length * reachOf[i] * (0.92 + rand() * 0.14);
    const sway = faceW * (0.03 + rand() * 0.05) * (rand() < 0.5 ? -1 : 1);
    const tipX = onJaw.x + (chin.x - onJaw.x) * 0.5 + side * faceW * 0.04;
    const curve = [
      root,
      hang(onJaw, side * faceW * 0.07 + sway, len * 0.32),
      hang({ x: onJaw.x + (tipX - onJaw.x) * 0.7, y: onJaw.y }, -sway, len * 0.68),
      hang({ x: tipX, y: onJaw.y }, sway * 0.5, len),
    ];
    const widthAt = (u) => rootWidth * (1 + 0.12 * Math.sin(Math.min(1, u * 2.2) * Math.PI)) * taper(u, 1.45);
    inkLock(ctx, tone, lineWidth, curve, widthAt, rand, { lines: i === 2 ? 3 : 2 });
  }

  // Ink the edge where beard meets skin.
  if (lineWidth) {
    ctx.strokeStyle = tone.line;
    ctx.lineWidth = lineWidth * 0.8;
    ctx.beginPath();
    smooth(skinEdge, true);
    ctx.stroke();
  }

  // Moustache whiskers: out along the upper lip, then long and straight down.
  for (const dir of sides) {
    const corner = dir < 0 ? face.mouthL : face.mouthR;
    const halfMouth = dist(corner, mouthMid);
    const root = add(lerp(face.noseBase, face.lipTop, 0.6), right, dir * faceW * 0.012);
    const len = length * (0.48 + rand() * 0.08);
    const turnAt = add(add(corner, right, dir * faceW * 0.05), down, -faceH * 0.045);
    const curve = [
      root,
      add(add(root, right, dir * (halfMouth * 0.9 + faceW * 0.03)), down, -faceH * 0.03),
      hang(turnAt, dir * faceW * 0.08, len * 0.3),
      hang(turnAt, dir * faceW * (0.02 + rand() * 0.04), len),
    ];
    const w0 = faceW * 0.05;
    inkLock(ctx, tone, lineWidth, curve, (u) => w0 * (0.55 + 0.45 * Math.min(1, u / 0.15)) * taper(u, 1.2), rand, { lines: 0 });
  }
  ctx.restore();
}

export function drawBeard(ctx, face, seed) {
  if (face.anime) drawAnimeBeard(ctx, face, seed);
  else drawPhotoBeard(ctx, face, seed);
}
