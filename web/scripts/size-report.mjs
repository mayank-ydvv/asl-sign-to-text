// First-load download size of web/dist: raw and gzip (level 9) per file and in total.
// Usage: npm run build && node scripts/size-report.mjs
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { gzipSync } from 'node:zlib';

const DIST = new URL('../dist/', import.meta.url).pathname;

function* walk(dir) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) yield* walk(p);
    else yield p;
  }
}

const rows = [...walk(DIST)].map((p) => {
  const buf = readFileSync(p);
  return { file: relative(DIST, p), raw: buf.length, gzip: gzipSync(buf, { level: 9 }).length };
}).sort((a, b) => b.raw - a.raw);

const mb = (n) => (n / 1e6).toFixed(2).padStart(7);
for (const r of rows) console.log(`${mb(r.raw)} MB raw ${mb(r.gzip)} MB gzip  ${r.file}`);
const total = (k) => rows.reduce((s, r) => s + r[k], 0);
console.log(`${mb(total('raw'))} MB raw ${mb(total('gzip'))} MB gzip  total (${rows.length} files)`);
