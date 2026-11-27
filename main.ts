// png-squeeze: squeeze 1280x720 RGBA screenshots into the smallest lossless PNG.
// Node 22, standard library only. Reads /input/<id>/image.png for i001..i008 and
// writes /output/<id>/image.png. Deterministic: a fixed set of candidates is tried
// for every image and the smallest output wins, so two runs write identical bytes.
//
// Pipeline per image:
//   1. Decode the stored PNG (colour type 6, unfiltered rows) with node:zlib.
//   2. Analyse pixels: distinct colours, all-grey?, all-opaque?
//      -> pick the cheapest colour type: palette (<=256 colours, +tRNS if needed),
//         grey (type 0), grey+alpha (type 4), RGB (type 2), else RGBA (type 6).
//   3. Filter rows: per-row best of the five PNG filters by minimum sum of absolute
//      values of the signed filtered bytes; also try fixed-Paeth rows.
//   4. Deflate each candidate with zlib level 9 (and Z_FILTERED / Z_RLE variants
//      where they can help) and keep the smallest PNG.
// No clock, no network, no environment input affects the output bytes.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { inflateSync, deflateSync, constants as Z } from 'node:zlib';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const IDS = readdirSync(INPUT).filter((n) => /^i\d{3}$/.test(n)).sort();

// ---------------------------------------------------------------- CRC32
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 'ascii');
  data.copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}

// ---------------------------------------------------------------- decode
function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePng(buf) {
  if (buf.readUInt32BE(0) !== 0x89504e47 || buf.readUInt32BE(4) !== 0x0d0a1a0a) {
    throw new Error('not a PNG');
  }
  let off = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString('ascii', off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === 'IDAT') {
      idat.push(data);
    } else if (type === 'IEND') {
      break;
    }
    off += 12 + len;
  }
  if (bitDepth !== 8 || colorType !== 6) throw new Error('expected 8-bit RGBA input');
  const raw = inflateSync(Buffer.concat(idat));
  const stride = width * 4;
  const rgba = Buffer.alloc(width * height * 4);
  let prev = Buffer.alloc(stride);
  let p = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[p++];
    const row = raw.subarray(p, p + stride);
    p += stride;
    const out = rgba.subarray(y * stride, (y + 1) * stride);
    for (let x = 0; x < stride; x++) {
      const a = x >= 4 ? out[x - 4] : 0;
      const b = prev[x];
      const c = x >= 4 ? prev[x - 4] : 0;
      const v = row[x];
      if (f === 0) out[x] = v;
      else if (f === 1) out[x] = (v + a) & 0xff;
      else if (f === 2) out[x] = (v + b) & 0xff;
      else if (f === 3) out[x] = (v + ((a + b) >> 1)) & 0xff;
      else out[x] = (v + paeth(a, b, c)) & 0xff;
    }
    prev = Buffer.from(out);
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- filters
function filterRow(out, row, prev, bpp, type) {
  const n = row.length;
  for (let i = 0; i < n; i++) {
    const a = i >= bpp ? row[i - bpp] : 0;
    const b = prev[i];
    const c = i >= bpp ? prev[i - bpp] : 0;
    const v = row[i];
    if (type === 0) out[i] = v;
    else if (type === 1) out[i] = (v - a) & 0xff;
    else if (type === 2) out[i] = (v - b) & 0xff;
    else if (type === 3) out[i] = (v - ((a + b) >> 1)) & 0xff;
    else out[i] = (v - paeth(a, b, c)) & 0xff;
  }
}
function rowCost(filtered) {
  let s = 0;
  for (let i = 0; i < filtered.length; i++) {
    const v = filtered[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// Filter the whole image with a per-row choice (strategy 'msad') or one fixed
// filter for every row (strategy 0..4). Returns the filtered byte stream.
function applyFilters(pixels, width, height, bpp, strategy) {
  const stride = width * bpp;
  const out = Buffer.alloc(height * (stride + 1));
  const tmp = Buffer.alloc(stride);
  const prev = Buffer.alloc(stride);
  let op = 0;
  for (let y = 0; y < height; y++) {
    const row = pixels.subarray(y * stride, (y + 1) * stride);
    let best = 0;
    if (strategy === 'msad') {
      let bestCost = Infinity;
      for (let f = 0; f < 5; f++) {
        filterRow(tmp, row, prev, bpp, f);
        const c = rowCost(tmp);
        if (c < bestCost) {
          bestCost = c;
          best = f;
        }
      }
    } else {
      best = strategy;
    }
    out[op++] = best;
    filterRow(tmp, row, prev, bpp, best);
    tmp.copy(out, op);
    op += stride;
    prev.set(row);
  }
  return out;
}

// ---------------------------------------------------------------- encode
function encodePng(pixels, width, height, colorType, palette, trns, zlibOpts) {
  const bpp = colorType === 0 ? 1 : colorType === 2 ? 3 : colorType === 3 ? 1 : colorType === 4 ? 2 : 4;
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8;
  ihdr[9] = colorType;
  const parts = [Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr)];
  if (palette) {
    const plte = Buffer.alloc(palette.length * 3);
    for (let i = 0; i < palette.length; i++) {
      plte[i * 3] = (palette[i] >>> 16) & 0xff;
      plte[i * 3 + 1] = (palette[i] >>> 8) & 0xff;
      plte[i * 3 + 2] = palette[i] & 0xff;
    }
    parts.push(chunk('PLTE', plte));
    if (trns) parts.push(chunk('tRNS', Buffer.from(trns)));
  }
  const filtered = applyFilters(pixels, width, height, bpp, zlibOpts.filter);
  const idat = deflateSync(filtered, {
    level: 9,
    memLevel: 9,
    strategy: zlibOpts.strategy ?? Z.Z_DEFAULT_STRATEGY,
  });
  parts.push(chunk('IDAT', idat));
  parts.push(chunk('IEND', Buffer.alloc(0)));
  return Buffer.concat(parts);
}

// ---------------------------------------------------------------- per image
function squeezeOne(id) {
  const { width, height, rgba } = decodePng(readFileSync(join(INPUT, id, 'image.png')));
  const n = width * height;

  // --- analyse: grey?, opaque?, distinct colours (cap the count at 257) ---
  let grey = true;
  let opaque = true;
  const counts = new Map();
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3];
    if (r !== g || g !== b) grey = false;
    if (a !== 255) opaque = false;
    if (counts.size <= 256) {
      const key = (r << 24) | (g << 16) | (b << 8) | a;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  const usePalette = counts.size <= 256;

  // --- candidate representations (pixels, colour type, palette, tRNS) ---
  const reps = [];
  if (usePalette) {
    const byFreq = [...counts.entries()].sort((x, y) => y[1] - x[1]).map((e) => e[0]);
    const byRgb = [...counts.keys()].sort((x, y) => (x >>> 0) - (y >>> 0));
    for (const order of [byFreq, byRgb]) {
      const indexOf = new Map();
      order.forEach((key, idx) => indexOf.set(key, idx));
      const idx = Buffer.alloc(n);
      for (let i = 0; i < n; i++) {
        const key =
          (rgba[i * 4] << 24) | (rgba[i * 4 + 1] << 16) | (rgba[i * 4 + 2] << 8) | rgba[i * 4 + 3];
        idx[i] = indexOf.get(key);
      }
      const pal = order.map((k) => (k >>> 8) & 0xffffff);
      let tr = null;
      if (!opaque) {
        tr = order.map((k) => k & 0xff);
        while (tr.length && tr[tr.length - 1] === 255) tr.pop();
        if (!tr.length) tr = null;
      }
      reps.push({ pixels: idx, colorType: 3, palette: pal, trns: tr });
    }
  }
  let pixels;
  let colorType;
  if (grey && opaque) {
    colorType = 0;
    pixels = Buffer.alloc(n);
    for (let i = 0; i < n; i++) pixels[i] = rgba[i * 4];
  } else if (grey) {
    colorType = 4;
    pixels = Buffer.alloc(n * 2);
    for (let i = 0; i < n; i++) {
      pixels[i * 2] = rgba[i * 4];
      pixels[i * 2 + 1] = rgba[i * 4 + 3];
    }
  } else if (opaque) {
    colorType = 2;
    pixels = Buffer.alloc(n * 3);
    for (let i = 0; i < n; i++) {
      pixels[i * 3] = rgba[i * 4];
      pixels[i * 3 + 1] = rgba[i * 4 + 1];
      pixels[i * 3 + 2] = rgba[i * 4 + 2];
    }
  } else {
    colorType = 6;
    pixels = rgba;
  }
  reps.push({ pixels, colorType, palette: null, trns: null });

  // --- candidate compressions: every fixed filter + per-row MSAD, smallest wins.
  // Fixed filters beat per-row MSAD here: one filter for the whole image keeps
  // byte patterns stable across rows, which zlib's LZ77 matches far better.
  // Then retry the winner with Z_FILTERED, which sometimes helps filtered data.
  const FILTERS = [0, 1, 2, 3, 4, 'msad'];
  let best = null;
  let bestSpec = null;
  for (const rep of reps) {
    for (const f of FILTERS) {
      const png = encodePng(rep.pixels, width, height, rep.colorType, rep.palette, rep.trns, {
        filter: f,
      });
      if (!best || png.length < best.length) {
        best = png;
        bestSpec = { rep, filter: f, strategy: Z.Z_DEFAULT_STRATEGY };
      }
    }
  }
  const retry = encodePng(
    bestSpec.rep.pixels, width, height, bestSpec.rep.colorType,
    bestSpec.rep.palette, bestSpec.rep.trns,
    { filter: bestSpec.filter, strategy: Z.Z_FILTERED },
  );
  if (retry.length < best.length) best = retry;
  return best;
}

// ---------------------------------------------------------------- main
for (const id of IDS) {
  const out = squeezeOne(id);
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'image.png'), out);
}
