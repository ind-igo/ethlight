// Fill the bucket from a capture directory through the load Worker.
// usage: bun scripts/upload.ts <capture-dir> <load-url>   (ADMIN_TOKEN from .env)
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";

const [dir, base] = process.argv.slice(2);
const token = process.env.ADMIN_TOKEN;
if (!dir || !base || !token) throw new Error("usage: bun scripts/upload.ts <capture-dir> <load-url>, ADMIN_TOKEN set");

const files: string[] = [];
const walk = (d: string) => {
  for (const f of readdirSync(d)) {
    const p = join(d, f);
    statSync(p).isDirectory() ? walk(p) : files.push(p);
  }
};
walk(dir);

let done = 0;
let next = 0;
const worker = async () => {
  while (next < files.length) {
    const p = files[next++];
    const key = relative(dir, p);
    for (let attempt = 0; ; attempt++) {
      const res = await fetch(`${base}/objects/${key}`, {
        method: "PUT",
        headers: { authorization: `Bearer ${token}` },
        body: readFileSync(p),
      }).catch((e) => e as Error);
      if (res instanceof Response && res.ok) break;
      if (attempt === 4) throw new Error(`${key}: ${res instanceof Response ? res.status : res.message}`);
      await Bun.sleep(500 * 2 ** attempt);
    }
    if (++done % 2000 === 0) console.log(`${done}/${files.length}`);
  }
};
await Promise.all(Array.from({ length: 32 }, worker));
console.log(`uploaded ${done} objects`);
