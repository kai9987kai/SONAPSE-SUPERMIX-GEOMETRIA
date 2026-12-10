/* GMTR v1 GRU runtime in plain JavaScript (browser + Node, no dependencies).
 * Mirrors runtime_c99/gmtr_rt.c: verifies the SHA-256 trailer, decodes f32 / f16 / int8|4|3|2_row / ternary_row /
 * binary_row / binfactor tensors, and runs binfactor matvecs straight from the packed sign bits.
 * Parity with the Python reference is tested in tests/test_runtime_js.py. MIT licence (see LICENSE). */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.GMTR = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---------------------------------------------------------------- SHA-256
  const K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);

  function sha256(bytes) {
    const n = bytes.length, padLen = ((n + 9 + 63) >> 6) << 6;
    const p = new Uint8Array(padLen);
    p.set(bytes); p[n] = 0x80;
    const bits = n * 8;
    for (let i = 0; i < 8; i++) p[padLen - 1 - i] = Math.floor(bits / Math.pow(2, 8 * i)) & 0xff;
    const H = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
    const w = new Uint32Array(64);
    const rotr = (x, k) => (x >>> k) | (x << (32 - k));
    for (let o = 0; o < padLen; o += 64) {
      for (let i = 0; i < 16; i++) w[i] = (p[o + 4 * i] << 24) | (p[o + 4 * i + 1] << 16) | (p[o + 4 * i + 2] << 8) | p[o + 4 * i + 3];
      for (let i = 16; i < 64; i++) {
        const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
        const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
        w[i] = (w[i - 16] + s0 + w[i - 7] + s1) | 0;
      }
      let [a, b, c, d, e, f, g, h] = H;
      for (let i = 0; i < 64; i++) {
        const t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) | 0;
        const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) | 0;
        h = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
      }
      H[0] += a; H[1] += b; H[2] += c; H[3] += d; H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    const out = new Uint8Array(32);
    for (let i = 0; i < 8; i++) { out[4 * i] = H[i] >>> 24; out[4 * i + 1] = (H[i] >>> 16) & 255; out[4 * i + 2] = (H[i] >>> 8) & 255; out[4 * i + 3] = H[i] & 255; }
    return out;
  }

  // ---------------------------------------------------------------- decoding
  function f16(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * m * Math.pow(2, -24);
    if (e === 31) return m ? NaN : s * Infinity;
    return s * (1 + m / 1024) * Math.pow(2, e - 15);
  }
  const INT_BITS = { int8_row: 8, int4_row: 4, int3_row: 3, int2_row: 2, ternary_row: 2 };

  function section(t, name, pl, need) {
    const s = t.sections && t.sections[name];
    if (!s || s.nbytes !== need || s.offset < 0 || s.offset + s.nbytes > pl.length) throw new Error("GMTR format: section " + name);
    return pl.subarray(s.offset, s.offset + s.nbytes);
  }
  function f16arr(b, n) { const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = f16(dv.getUint16(2 * i, true)); return o; }

  function decode(t, pl) {
    const [r, c] = t.shape, n = r * c, enc = t.encoding;
    if (!(r > 0 && c > 0 && r <= 65536 && c <= 65536)) throw new Error("GMTR shape");
    if (enc === "binfactor") {
      const paths = t.ranks.map((R, k) => {
        if (!(R > 0 && R <= 1024 && R <= Math.min(r, c))) throw new Error("GMTR rank");
        return { R, U: section(t, `p${k}.U`, pl, (r * R + 7) >> 3), V: section(t, `p${k}.V`, pl, (c * R + 7) >> 3),
          h: f16arr(section(t, `p${k}.h`, pl, 2 * r), r), l: f16arr(section(t, `p${k}.l`, pl, 2 * R), R), g: f16arr(section(t, `p${k}.g`, pl, 2 * c), c) };
      });
      if (!paths.length) throw new Error("GMTR format: no paths");
      return { kind: "binfactor", rows: r, cols: c, paths };
    }
    const W = new Float32Array(n);
    if (enc === "f32") { const d = section(t, "data", pl, 4 * n), dv = new DataView(d.buffer, d.byteOffset, d.byteLength); for (let i = 0; i < n; i++) W[i] = dv.getFloat32(4 * i, true); }
    else if (enc === "f16") { W.set(f16arr(section(t, "data", pl, 2 * n), n)); }
    else if (enc === "binary_row") {
      const d = section(t, "data", pl, (n + 7) >> 3), sc = f16arr(section(t, "scale", pl, 2 * r), r);
      for (let i = 0; i < n; i++) W[i] = ((d[i >> 3] >> (7 - (i & 7))) & 1 ? 1 : -1) * sc[(i / c) | 0];
    } else if (INT_BITS[enc]) {
      const bits = INT_BITS[enc], d = section(t, "data", pl, bits === 8 ? n : (n * bits + 7) >> 3), sc = f16arr(section(t, "scale", pl, 2 * r), r);
      for (let i = 0; i < n; i++) {
        let v;
        if (bits === 8) v = (d[i] << 24) >> 24;
        else { v = 0; const bp = i * bits; for (let b = 0; b < bits; b++) v |= ((d[(bp + b) >> 3] >> ((bp + b) & 7)) & 1) << b; if (v & (1 << (bits - 1))) v -= 1 << bits; }
        W[i] = v * sc[(i / c) | 0];
      }
    } else throw new Error("GMTR unsupported encoding " + enc);
    return { kind: "dense", rows: r, cols: c, W };
  }

  function matvec(M, x, y) {
    const { rows, cols } = M;
    if (M.kind === "dense") { for (let i = 0; i < rows; i++) { let s = 0; const o = i * cols; for (let k = 0; k < cols; k++) s += M.W[o + k] * x[k]; y[i] = s; } return; }
    y.fill(0);
    for (const p of M.paths) {
      const R = p.R, t = new Float64Array(R);
      for (let i = 0; i < cols; i++) { const gx = p.g[i] * x[i], base = i * R; for (let k = 0; k < R; k++) { const b = base + k; t[k] += (p.V[b >> 3] >> (7 - (b & 7))) & 1 ? gx : -gx; } }
      for (let k = 0; k < R; k++) t[k] *= p.l[k];
      for (let i = 0; i < rows; i++) { let s = 0; const base = i * R; for (let k = 0; k < R; k++) { const b = base + k; s += (p.U[b >> 3] >> (7 - (b & 7))) & 1 ? t[k] : -t[k]; } y[i] += p.h[i] * s; }
    }
  }

  function load(bytes) {
    if (!(bytes instanceof Uint8Array)) bytes = new Uint8Array(bytes);
    const len = bytes.length, dv = new DataView(bytes.buffer, bytes.byteOffset, len);
    if (len < 44 || String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]) !== "GMTR") throw new Error("GMTR format: magic");
    if (dv.getUint16(4, true) !== 1 || dv.getUint16(6, true) !== 0) throw new Error("GMTR unsupported version");
    const hlen = dv.getUint32(8, true);
    if (hlen > (1 << 20) || 12 + hlen > len - 32) throw new Error("GMTR format: header length");
    const dig = sha256(bytes.subarray(0, len - 32));
    for (let i = 0; i < 32; i++) if (dig[i] !== bytes[len - 32 + i]) throw new Error("GMTR checksum mismatch");
    const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + hlen)));
    const p0 = Math.ceil((12 + hlen) / 8) * 8;
    const pl = bytes.subarray(p0, len - 32);
    const T = {};
    for (const t of header.tensors) T[t.name] = decode(t, pl);
    for (const nm of ["w_ih", "w_hh", "head_w", "b_ih", "b_hh", "head_b"]) if (!T[nm]) throw new Error("GMTR missing " + nm);
    const H = T.w_hh.cols;
    if (T.w_ih.rows !== 3 * H || T.w_hh.rows !== 3 * H || T.head_w.rows !== 4 || T.head_w.cols !== H) throw new Error("GMTR shape");
    const vec = (M) => { if (M.kind !== "dense") throw new Error("GMTR bias must be dense"); return M.W; };
    return new GRU(header, T, vec(T.b_ih), vec(T.b_hh), vec(T.head_b), len);
  }

  class GRU {
    constructor(header, T, bih, bhh, hb, nbytes) {
      Object.assign(this, { header, T, bih, bhh, hb, nbytes });
      this.H = T.w_hh.cols; this.inDim = T.w_ih.cols;
      this.h = new Float64Array(this.H); this.gi = new Float64Array(3 * this.H); this.gh = new Float64Array(3 * this.H);
      this.logits = new Float64Array(4);
    }
    reset() { this.h.fill(0); }
    step(obs) {
      const H = this.H, { gi, gh, h } = this, sig = (v) => 1 / (1 + Math.exp(-v));
      matvec(this.T.w_ih, obs, gi); matvec(this.T.w_hh, h, gh);
      for (let i = 0; i < 3 * H; i++) { gi[i] += this.bih[i]; gh[i] += this.bhh[i]; }
      for (let i = 0; i < H; i++) {
        const r = sig(gi[i] + gh[i]), z = sig(gi[H + i] + gh[H + i]), n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
        h[i] = (1 - z) * n + z * h[i];
      }
      matvec(this.T.head_w, h, this.logits);
      let best = 0;
      for (let i = 0; i < 4; i++) { this.logits[i] += this.hb[i]; if (this.logits[i] > this.logits[best]) best = i; }
      return best;
    }
    describe() {
      const k = (M) => M.kind === "binfactor" ? "binfactor r=" + M.paths.map((p) => p.R).join("+") : "dense";
      return { hidden: this.H, in_dim: this.inDim, w_ih: k(this.T.w_ih), w_hh: k(this.T.w_hh), file_bytes: this.nbytes };
    }
  }

  return { load, sha256, f16 };
});
