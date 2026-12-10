#!/usr/bin/env node
/* Node CLI with the same interface and output as runtime_c99/gmtr_cli:
 *   node gmtr_cli.js info model.gmtr
 *   node gmtr_cli.js replay model.gmtr obs.bin   ->  "<episode> <t> <action> <l0> <l1> <l2> <l3>" per step */
"use strict";
const fs = require("fs");
const GMTR = require("./gmtr.js");
const [, , cmd, modelPath, obsPath] = process.argv;
if (!cmd || !modelPath) { console.error("usage: gmtr_cli.js info|replay model.gmtr [obs.bin]"); process.exit(2); }
let m;
try { m = GMTR.load(fs.readFileSync(modelPath)); } catch (e) { console.error("load failed: " + e.message); process.exit(1); }
if (cmd === "info") { const d = m.describe(); console.log(Object.entries(d).map(([k, v]) => `${k}=${v}`).join(" ")); process.exit(0); }
const buf = fs.readFileSync(obsPath), dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
let pos = 4; const out = [];
const neps = dv.getUint32(0, true), x = new Float64Array(m.inDim);
for (let ep = 0; ep < neps; ep++) {
  const T = dv.getUint32(pos, true); pos += 4; m.reset();
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < m.inDim; i++, pos += 4) x[i] = dv.getFloat32(pos, true);
    const a = m.step(x);
    out.push(`${ep} ${t} ${a} ${Array.from(m.logits).map((v) => v.toPrecision(9)).join(" ")}`);
  }
}
process.stdout.write(out.join("\n") + "\n");
