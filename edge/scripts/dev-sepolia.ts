// Local preview of the ethlight-sepolia page: `bun scripts/dev-sepolia.ts`.
// Serves sepolia/ and passes API paths to the live node, so the page is
// same-origin with the API (and can read cf-cache-status) as it is deployed.
const LIVE = "https://ethlight-sepolia.indigo.foo";
const at = (p: string) => new URL(p, import.meta.url).pathname;

const server = Bun.serve({
  port: Number(process.env.PORT ?? 8787),
  async fetch(req) {
    const { pathname, search } = new URL(req.url);
    if (pathname === "/") return new Response(Bun.file(at("../sepolia/index.html")));
    if (pathname === "/evm.wasm") {
      return new Response(Bun.file(at("../sepolia/evm.wasm")), {
        headers: { "content-type": "application/wasm" },
      });
    }
    if (pathname === "/app.js") {
      const out = await Bun.build({ entrypoints: [at("../page/live.ts")], target: "browser" });
      if (!out.success) return new Response(out.logs.join("\n"), { status: 500 });
      return new Response(out.outputs[0], { headers: { "content-type": "text/javascript" } });
    }
    const r = await fetch(LIVE + pathname + search);
    const headers = new Headers();
    for (const h of ["content-type", "cache-control", "cf-cache-status"]) {
      const v = r.headers.get(h);
      if (v) headers.set(h, v);
    }
    return new Response(r.body, { status: r.status, headers });
  },
});
console.log(`ethlight-sepolia preview on http://localhost:${server.port}`);
