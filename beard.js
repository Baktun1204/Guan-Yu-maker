// Beard rendering. Two styles share one layout: a photographic beard built
// from thousands of shaded hairs, and a cel-shaded beard built from inked
// locks for drawn characters.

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

  const layer = document.createElement("canvas");
  layer.width = target.canvas.width;
  layer.height = target.canvas.height;
  const ctx = layer.getContext("2d");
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
      shortHair(root, d, faceW * (0.05 + rand() * 0.06), 0.55 + 0.4 * rand());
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

function drawAnimeBeard(ctx, face, seed) {
  const rand = mulberry32(seed);
  const { right, down, faceW, faceH } = face;
  const lockCount = 7;
  const { hairline, locks, fall, across } = layout(face, rand, lockCount);
  const tone = face.tone || { base: "#1c1b20", light: "#44434d", line: "#09090b" };
  const lineWidth = Math.max(1.2, face.lineWidth || faceW * 0.011);

  ctx.save();
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  const inkShape = (trace) => {
    ctx.beginPath();
    trace();
    ctx.closePath();
    ctx.fillStyle = tone.base;
    ctx.fill();
    ctx.strokeStyle = tone.line;
    ctx.lineWidth = lineWidth;
    ctx.stroke();
  };
  // A tapered sliver of highlight between two points along a curve.
  const streak = (p0, p1, p2, p3, from, to, width) => {
    const a = bezierPoint(p0, p1, p2, p3, from);
    const m = bezierPoint(p0, p1, p2, p3, (from + to) / 2);
    const b = bezierPoint(p0, p1, p2, p3, to);
    const nx = -(b.y - a.y), ny = b.x - a.x;
    const nl = Math.hypot(nx, ny) || 1;
    const off = { x: (nx / nl) * width, y: (ny / nl) * width };
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(m.x + off.x, m.y + off.y, b.x, b.y);
    ctx.quadraticCurveTo(m.x - off.x * 0.2, m.y - off.y * 0.2, a.x, a.y);
    ctx.fillStyle = tone.light;
    ctx.fill();
  };

  // Outer locks first so the central ones overlap them.
  const order = locks.map((_, i) => i).sort((a, b) => Math.abs(locks[b].side) - Math.abs(locks[a].side));
  for (const i of order) {
    const lock = locks[i];
    const ta = Math.max(0, i / lockCount - 0.05);
    const tb = Math.min(1, (i + 1) / lockCount + 0.05);
    const A = pointAlong(hairline, ta);
    const B = pointAlong(hairline, tb);
    const half = Math.max(dist(A, B) * 0.62, faceW * 0.07);
    const drop = faceH * 0.3;
    const a1 = add(add(A, fall, drop), across, lock.side * faceW * 0.05);
    const a2 = add(lock.mid, across, -half);
    const b2 = add(lock.mid, across, half);
    const b1 = add(add(B, fall, drop), across, lock.side * faceW * 0.05);
    inkShape(() => {
      ctx.moveTo(A.x, A.y);
      ctx.bezierCurveTo(a1.x, a1.y, a2.x, a2.y, lock.tip.x, lock.tip.y);
      ctx.bezierCurveTo(b2.x, b2.y, b1.x, b1.y, B.x, B.y);
      for (let k = 1; k <= 8; k++) {
        const p = pointAlong(hairline, tb + ((ta - tb) * k) / 8);
        ctx.lineTo(p.x, p.y);
      }
    });
    const M = lerp(A, B, 0.5);
    const m1 = add(add(M, fall, drop), across, lock.side * faceW * 0.05);
    const from = 0.22 + rand() * 0.1;
    streak(M, m1, add(lock.mid, across, half * (rand() - 0.5) * 0.6), lock.tip, from, from + 0.3 + rand() * 0.12, half * 0.3);
  }

  // Moustache: one inked whisker per side, from under the nose out past the
  // mouth corner and down.
  for (const dir of face.moustacheSides || [-1, 1]) {
    const corner = dir < 0 ? face.mouthL : face.mouthR;
    const root = add(lerp(face.noseBase, face.lipTop, 0.55), right, dir * faceW * 0.008);
    const out = (p, sideways, along) => add(add(p, right, dir * faceW * sideways), fall, faceH * along);
    const tip = out(corner, 0.1, 0.5 + rand() * 0.08);
    const o1 = out(corner, -0.02, -0.11);
    const o2 = out(corner, 0.2, 0.12);
    const i2 = out(corner, 0.07, 0.16);
    const i1 = out(corner, -0.03, -0.015);
    const rootLow = add(root, down, faceH * 0.045);
    inkShape(() => {
      ctx.moveTo(root.x, root.y);
      ctx.bezierCurveTo(o1.x, o1.y, o2.x, o2.y, tip.x, tip.y);
      ctx.bezierCurveTo(i2.x, i2.y, i1.x, i1.y, rootLow.x, rootLow.y);
    });
    streak(lerp(root, rootLow, 0.4), lerp(o1, i1, 0.45), lerp(o2, i2, 0.45), tip, 0.3, 0.62, faceW * 0.012);
  }
  ctx.restore();
}

export function drawBeard(ctx, face, seed) {
  if (face.anime) drawAnimeBeard(ctx, face, seed);
  else drawPhotoBeard(ctx, face, seed);
}
