// Node test for assets/loader.js against real HF shards. Run: node build/test_loader.mjs
// The loader's https:// CDN imports are resolved with a tiny network module hook (same bundles as the browser).
import { register } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { deflateSync, crc32 } from 'node:zlib';
import assert from 'node:assert/strict';

register('data:text/javascript,' + encodeURIComponent(`
  export async function resolve(spec, ctx, next) {
    if (spec.startsWith('https:') || ctx.parentURL?.startsWith('https:'))
      return { url: new URL(spec, ctx.parentURL).href, shortCircuit: true };
    return next(spec, ctx);
  }
  export async function load(url, ctx, next) {
    if (!url.startsWith('https:')) return next(url, ctx);
    return { format: 'module', source: await (await fetch(url)).text(), shortCircuit: true };
  }`));
const { loadRGB, loadMask } = await import('../assets/loader.js');

const HF = 'https://huggingface.co/datasets/ibm-esa-geospatial';
const RGB_URL = `${HF}/TerraMesh/resolve/main/val/S2RGB/majortom_shard_000001.tar`;
const MASK_URL = `${HF}/TerraMesh-Masks/resolve/main/val/BINARY_MASK/majortom_shard_000001.tar`;
const KEY = 'majortom_val_0000002';

// Walk tar headers with Range requests until `name` is found; returns the member's data offset and size.
async function findMember(url, name) {
  for (let pos = 0, n = 0; n < 20; n++) {
    const h = new Uint8Array(await (await fetch(url, { headers: { Range: `bytes=${pos}-${pos + 511}` } })).arrayBuffer());
    const str = (a, b) => new TextDecoder().decode(h.subarray(a, b)).replace(/\0.*$/s, '');
    const size = parseInt(str(124, 136), 8), type = str(156, 157);
    if (type !== 'x' && str(0, 100) === name) return { offset: pos + 512, size };
    pos += 512 + Math.ceil(size / 512) * 512;  // PAX headers ('x') are their own member before the real one
  }
  throw new Error(`${name} not in first members of ${url}`);
}

function writePNG(path, w, h, rgba) {
  const rows = new Uint8Array(h * (4 * w + 1));
  for (let y = 0; y < h; y++) rows.set(rgba.subarray(4 * w * y, 4 * w * (y + 1)), y * (4 * w + 1) + 1);
  const chunk = (type, d) => {
    const b = Buffer.alloc(12 + d.length);
    b.writeUInt32BE(d.length); b.write(type, 4); Buffer.from(d).copy(b, 8);
    b.writeUInt32BE(crc32(b.subarray(4, 8 + d.length)), 8 + d.length);
    return b;
  };
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w); ihdr.writeUInt32BE(h, 4); ihdr.set([8, 6], 8);
  writeFileSync(path, Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr), chunk('IDAT', deflateSync(rows)), chunk('IEND', [])]));
}

const time = async (label, f) => { const t = performance.now(); const r = await f(); console.log(`${label}: ${(performance.now() - t).toFixed(0)} ms`); return r; };
const rgbMember = await time('find rgb member', () => findMember(RGB_URL, `${KEY}.zarr.zip`));
const maskMember = await time('find mask member', () => findMember(MASK_URL, `${KEY}.npy`));
console.log({ rgbMember, maskMember });

const img = await time('loadRGB (1 request)', () => loadRGB(RGB_URL, rgbMember.offset, rgbMember.size));
assert.equal(img.width, 264); assert.equal(img.height, 264); assert.equal(img.data.length, 4 * 264 * 264);
const px = img.data.filter((_, i) => i % 4 < 3);
const mean = px.reduce((a, b) => a + b, 0) / px.length;
console.log('rgb display mean', mean.toFixed(1));
assert.ok(mean > 10 && mean < 245, 'image is not blank or saturated');

const mask = await time('loadMask (1 request)', () => loadMask(MASK_URL, maskMember.offset, maskMember.size, 1));
assert.equal(mask.length, 264 * 264);
assert.ok(mask.every(v => v <= 1), 'mask is binary');
console.log('mask fg fraction', (mask.reduce((a, b) => a + b, 0) / mask.length).toFixed(3));

const out = new URL('out/', import.meta.url);
mkdirSync(out, { recursive: true });
writePNG(new URL('loader_test_rgb.png', out), 264, 264, img.data);
writePNG(new URL('loader_test_mask.png', out), 264, 264, Uint8Array.from({ length: 4 * mask.length }, (_, i) => i % 4 === 3 ? 255 : 255 * mask[i >> 2]));
console.log('ok, wrote build/out/loader_test_{rgb,mask}.png');
