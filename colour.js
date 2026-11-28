// Colour helpers (OKLab) and the clothes recolouring.

export function boxBlur(src, w, h, r) {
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

const SRGB_TO_LINEAR = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  SRGB_TO_LINEAR[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function rgbToOklab(r8, g8, b8, out) {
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

export function oklabToRgb(L, a, b, out) {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  out[0] = linearToSrgb8(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s);
  out[1] = linearToSrgb8(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s);
  out[2] = linearToSrgb8(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s);
}

// Lightness matters less than hue/chroma when deciding which pixels share a
// "colour", so shading inside one garment stays in one cluster.
export const L_WEIGHT = 0.35;

// Find the dominant colour(s) of the clothing with k-means. Returns the
// centroids plus a flag for which of them count as the major colour.
export function findMajorColour(pixels, alpha) {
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
  return { cents, isMajor, k, majorL: cents[major * 3] / L_WEIGHT };
}

const GREEN_HUE = (148 * Math.PI) / 180;
const GREEN_A = Math.cos(GREEN_HUE);
const GREEN_B = Math.sin(GREEN_HUE);

export function recolourClothes(ctx, w, h, alpha, { protectInk = false } = {}) {
  const image = ctx.getImageData(0, 0, w, h);
  const px = image.data;
  const clusters = findMajorColour(px, alpha);
  if (!clusters) return false;
  const { cents, isMajor, k } = clusters;
  // On line art, leave the black ink lines alone unless the cloth itself is dark.
  const keepInk = protectInk && clusters.majorL > 0.4;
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
    if (keepInk) weight *= Math.min(1, Math.max(0, (lab[0] - 0.16) / 0.2));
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

