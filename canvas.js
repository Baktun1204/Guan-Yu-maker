// Scratch canvases. Safari on iPhone caps the total memory of all canvases
// on a page and is slow to reclaim discarded ones, so creating a fresh
// canvas for every crop eventually makes getContext() fail. Work canvases
// are therefore reused by name, and one-off canvases are released by hand.

const named = new Map();

// A reusable canvas of the given size (contents undefined).
export function scratch(name, width, height) {
  let c = named.get(name);
  if (!c) named.set(name, (c = document.createElement("canvas")));
  if (c.width !== width) c.width = width;
  if (c.height !== height) c.height = height;
  return c;
}

export function context(canvas, options) {
  const ctx = canvas.getContext("2d", options);
  if (!ctx) throw new Error("This browser ran out of canvas memory. Reload the page and try a smaller image.");
  return ctx;
}

// Frees a canvas's pixel memory right away.
export function release(canvas) {
  canvas.width = 0;
  canvas.height = 0;
}

export function releaseAll() {
  for (const c of named.values()) release(c);
}
