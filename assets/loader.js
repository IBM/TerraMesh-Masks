// Load single TerraMesh samples from Hugging Face tar shards via HTTP Range requests.
// `offset` is the start of a tar member's *data* (after any PAX header), `size` its byte length.
import { unzipSync } from 'https://cdn.jsdelivr.net/npm/fflate@0.8.2/+esm';
import Blosc from 'https://cdn.jsdelivr.net/npm/numcodecs@0.3.2/blosc/+esm';

const W = 264, N = W * W;
const blosc = new Blosc();

// HF answers each request with a redirect to a signed CDN URL (valid ~1 h). Reusing it per shard saves a round trip;
// on any failure (e.g. expiry) we go through the HF URL again.
const cdn = new Map();
async function fetchRange(url, offset, size) {
  const opt = { headers: { Range: `bytes=${offset}-${offset + size - 1}` } };
  let res = cdn.has(url) ? await fetch(cdn.get(url), opt).catch(() => null) : null;
  if (res?.status !== 206) { res = await fetch(url, opt); if (res.url !== url) cdn.set(url, res.url); }
  if (res.status !== 206) throw new Error(`Range request failed: HTTP ${res.status} for ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

// S2 RGB sample (<key>.zarr.zip) -> 264x264 RGBA. Bands are int16 but already 8-bit display RGB (0..255).
export async function loadRGB(url, offset, size) {
  const zip = unzipSync(await fetchRange(url, offset, size), { filter: f => f.name === 'bands/0.0.0.0' });
  const raw = await blosc.decode(zip['bands/0.0.0.0']);
  const bands = new Int16Array(raw.buffer, raw.byteOffset, 3 * N);  // [1,3,264,264], little-endian
  const data = new Uint8ClampedArray(4 * N);
  for (let i = 0; i < N; i++) {
    for (let c = 0; c < 3; c++) data[4 * i + c] = bands[c * N + i];
    data[4 * i + 3] = 255;
  }
  return typeof ImageData === 'undefined' ? { width: W, height: W, data } : new ImageData(data, W, W);
}

// Binary mask `index` from <key>.npy (bool/uint8, shape (n_masks,264,264), C order) -> Uint8Array(264*264) of 0/1.
// The npy header length is size % N (header < N bytes), so only the one mask is fetched.
export async function loadMask(url, offset, size, index) {
  return fetchRange(url, offset + size % N + index * N, N);
}
