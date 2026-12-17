import { Client } from "./client.ts";
import { parseCallInput, WasmEvmClient } from "./evm.ts";
import { changes } from "./changes.ts";

export function startTerminal({ currentTip, checkedHeader, describeTrust }) {
  let readTip, displayed, resultBlock;
  const $ = (s) => document.querySelector(s);
  const base = location.origin;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const delay = (ms) => new Promise((resolve) => setTimeout(resolve, reduced.matches ? 0 : ms));
  const fmt = (n) => n.toLocaleString("en-US");
  const historyRows = [];
  let paused = false,
    busy = false,
    latest = null,
    stage = 0;
  function log(n) {
    stage = n;
    $("#log").innerHTML = ["Receive header", "Check header hash", "Check change list", "Index changed accounts"]
      .map(
        (s, i) =>
          '<div class="' +
          (i < n ? "done" : i === n ? "active" : "") +
          '"><span>' +
          (i < n ? "<b>✓</b>" : i === n ? "›" : "·") +
          "</span>" +
          s +
          "</div>",
      )
      .join("");
  }
  function map(b, limit = 64) {
    let cols = "";
    for (let x = 0; x < 64; x++) {
      let col = "";
      for (let y = 0; y < 16; y++) {
        const count = b?.bins[y * 64 + x] || 0;
        col +=
          (x === limit
            ? "<i>│</i>"
            : x > limit || !count
              ? "·"
              : count === 1
                ? "<em>+</em>"
                : count === 2
                  ? "<b>▪</b>"
                  : "<b>█</b>") + "\n";
      }
      cols += "<span>" + col + "</span>";
    }
    $("#map").innerHTML = cols;
  }
  function table() {
    $("tbody").innerHTML = historyRows
      .map((b) => {
        const bars = Math.min(20, Math.ceil(b.count / 20));
        return (
          "<tr><td>" +
          fmt(b.number) +
          "</td><td>" +
          new Date(b.timestamp * 1000).toISOString().slice(11, 19) +
          "</td><td>" +
          fmt(b.count) +
          "</td><td>" +
          "▮".repeat(bars) +
          '<span style="color:var(--line)">' +
          "▮".repeat(20 - bars) +
          "</span></td><td>" +
          (b.bytes / 1024).toFixed(1) +
          " KiB</td><td></td><td>" +
          miniPath(b) +
          "</td></tr>"
        );
      })
      .join("");
    refreshRows();
  }
  async function get(path) {
    const r = await fetch(base + path, { signal: AbortSignal.timeout(9000) });
    if (!r.ok) throw Error("HTTP " + r.status);
    return r;
  }
  async function load(b) {
    if (!b.changeHash) throw Error("Header has no change list commitment");
    const bytes = new Uint8Array(await (await get("/v1/bal/" + b.changeHash)).arrayBuffer());
    return Object.assign(b, changes(bytes, b.changeHash));
  }
  // The in-memory client handles warm reads. Network reads skip the browser's
  // HTTP cache so an old CF-Cache-Status cannot be mistaken for a fresh hit.
  const weth = "0xfff9976782d46cc05630d1f6ebab18b2324d6b14";
  function tileClient() {
    return new Client(fetchTile, false);
  }
  async function fetchTile(path) {
    const response = await fetch(base + path, { cache: "no-store", signal: AbortSignal.timeout(9000) });
    if (!response.ok) throw Error("HTTP " + response.status);
    return {
      body: new Uint8Array(await response.arrayBuffer()),
      cache: response.headers.get("cf-cache-status")?.match(/^[A-Z_]+$/)?.[0] || "UNKNOWN",
    };
  }
  let warm = tileClient(),
    sequence = 0;
  const aliases = {
    weth,
    usdc: "0x1c7d4b196cb0c7b01d743fbc6116a902379c7238",
    uniswap: "0x0227628f3f023bb0b980b67d528571c95c6dac1c",
    "vitalik.eth": "0xd8da6bf26964af9d7eed9e03e53415d37aa96045",
  };
  const reader = $("#reader"),
    method = $("#method");
  let mode = "balance",
    executing = false,
    wasmBytes,
    shownBlock;
  const follow = { balance: true, storage: true, call: false };
  const actions = { balance: "Check balance", storage: "Read slot", call: "Run call" };
  const examples = {
    balance: [
      ["WETH", weth],
      ["vitalik.eth", aliases["vitalik.eth"]],
      ["USDC", aliases.usdc],
    ],
    storage: [
      ["WETH · slot 0", weth, "0"],
      ["USDC · slot 0", aliases.usdc, "0"],
    ],
    call: [
      ["USDC supply", aliases.usdc, "supply"],
      ["USDC balance", aliases.usdc, "balance"],
      ["WETH symbol", weth, "symbol"],
      ["Uniswap pool", aliases.uniswap, "pool"],
    ],
  };
  $("#account").value = $("#owner").value = weth;
  $("#contract").value = aliases.usdc;
  const params = {
    supply: [],
    symbol: [],
    balance: [["Wallet address", aliases["vitalik.eth"]]],
    pool: [
      ["Token A", weth],
      ["Token B", aliases.usdc],
      ["Fee tier", "3000"],
    ],
    custom: [
      ["Function signature", "balanceOf(address)"],
      ["Arguments (space separated)", aliases["vitalik.eth"]],
      ["Return type", "uint256"],
    ],
    raw: [["Calldata", "0x"]],
  };
  for (const [name, fields] of Object.entries(params)) {
    const group = document.createElement("div");
    group.id = "args-" + name;
    for (const [title, value] of fields) {
      const label = document.createElement("label"),
        field = document.createElement("input");
      label.textContent = title;
      field.value = value;
      field.required = !title.startsWith("Arguments") && title !== "Return type";
      label.append(field);
      group.append(label);
    }
    $("#arguments").append(group);
  }
  function syncFields() {
    for (const panel of reader.querySelectorAll(":scope > div")) panel.hidden = panel.id !== mode;
    for (const group of $("#arguments").children) group.hidden = group.id !== "args-" + method.value;
    for (const field of reader.querySelectorAll("input,select")) field.disabled = !!field.closest("[hidden]");
    $("#error").textContent = "";
  }
  function choose(next) {
    mode = next;
    for (const btn of $("#modes").children) btn.setAttribute("aria-pressed", String(btn.dataset.mode === mode));
    $("#run").textContent = actions[mode];
    $("#watch").checked = follow[mode];
    $("#examples").replaceChildren("Examples");
    for (const [name, address, extra] of examples[mode]) {
      const btn = document.createElement("button");
      btn.textContent = name;
      btn.onclick = () => {
        if (mode === "balance") $("#account").value = address;
        if (mode === "storage") {
          $("#owner").value = address;
          $("#slot").value = extra;
        }
        if (mode === "call") {
          $("#contract").value = address;
          method.value = extra;
          $("#args-" + extra)
            .querySelectorAll("input")
            .forEach((el, i) => (el.value = params[extra][i][1]));
        }
        syncFields();
        reader.requestSubmit();
      };
      $("#examples").append(btn);
    }
    syncFields();
  }
  for (const btn of $("#modes").children) btn.onclick = () => choose(btn.dataset.mode);
  method.onchange = syncFields;
  reader.oninput = () => ($("#error").textContent = "");
  choose("balance");
  function readForm() {
    const address = reader.querySelector("input:enabled").value.trim().toLowerCase();
    if (!/^0x[0-9a-f]{40}$/.test(address)) throw Error("Enter a 0x address with 40 hex digits.");
    const query = { op: mode, address, key: address, raw: "ETH balance" };
    if (mode === "storage") {
      const slot = $("#slot").value.trim();
      if (!/^(0x[0-9a-f]{1,64}|[0-9]{1,78})$/i.test(slot) || BigInt(slot) >= 2n ** 256n)
        throw Error("Use a decimal or hexadecimal slot up to 256 bits.");
      query.key += ":" + BigInt(slot).toString(16);
      query.raw = "Storage slot " + slot;
    }
    if (mode === "call") {
      const [a, b, c] = Array.from($("#arguments").querySelectorAll("input:enabled"), (el) => el.value.trim());
      const units = address === aliases.usdc ? "uint256:6 USDC" : address === weth ? "uint256:18 WETH" : "uint256";
      const expr = {
        supply: "totalSupply()(" + units + ")",
        balance: "balanceOf(address)(" + units + ") " + a,
        symbol: "symbol()(string)",
        pool: "getPool(address,address,uint24)(address) " + a + " " + b + " " + c,
        custom: a + (c ? "(" + c + ")" : "") + " " + b,
        raw: a,
      }[method.value];
      if (method.value === "raw" && !/^0x[0-9a-f]*$/i.test(a)) throw Error("Use 0x followed by hex calldata.");
      if (method.value === "pool" && (!/^\d+$/.test(c) || Number(c) >= 2 ** 24)) throw Error("Enter a valid fee tier.");
      query.spec = parseCallInput(address, expr);
      query.raw = query.spec.signature || "Raw call";
      if (method.value === "balance") query.raw += " · " + a;
    }
    return query;
  }
  let active = readForm();
  const evmCache = new Map();
  async function executeCall(block, spec, probe, token) {
    if (!wasmBytes) {
      wasmBytes = await (await get("/evm.wasm")).arrayBuffer();
    }
    const statuses = new Map();
    // Replay verified inputs into a fresh VM to show memory hits alongside downloads.
    const vm = await WasmEvmClient.fromBytes(new Uint8Array(await wasmBytes), async (path) => {
      if (token !== sequence) throw Error("Superseded");
      const stored = !probe && evmCache.get(path);
      const file = stored ? { body: stored, cache: "LOCAL" } : await fetchTile(path);
      statuses.set(path, file.cache);
      if (evmCache.size >= 512) evmCache.clear();
      evmCache.set(path, file.body);
      if (token === sequence)
        $("#stats").textContent = "#" + fmt(block.number) + " · executing locally · " + statuses.size + " files";
      return file;
    });
    const r = await vm.call(block.hash, { to: spec.to, data: spec.data }, spec.returnType);
    const steps = r.steps.map((s) => ({
      ...s,
      hash: s.path.split("/").pop().replace(/^0x/, ""),
      cache: statuses.get(s.path),
    }));
    return {
      steps,
      seen: steps.filter((s) => s.cache !== "LOCAL"),
      gas: r.gasUsed,
      failed: r.reverted || r.haltReason,
      value:
        r.reverted || r.haltReason
          ? r.revertReason || r.haltReason || "Execution reverted"
          : (r.decoded ?? r.outputHex),
      raw: r.outputHex,
    };
  }
  function output(value, error = false) {
    const el = $("#value");
    el.className = error ? "pending" : "hit";
    el.textContent = value;
  }
  reader.onsubmit = (e) => {
    e.preventDefault();
    try {
      active = readForm();
    } catch (error) {
      $("#error").textContent = error.message;
      return;
    }
    $("#error").textContent = "";
    runLatest();
  };
  async function runLatest() {
    const token = ++sequence;
    executing = true;
    $("#context").textContent = active.raw + " · " + active.address;
    $("#stats").textContent = "Checking latest header…";
    output("…");
    try {
      const block = await currentTip();
      if (token === sequence && (!readTip || block.number >= readTip.number)) readTip = block;
      if (token === sequence) await trace(block);
    } catch (error) {
      if (token !== sequence) return;
      executing = false;
      output(error.message, true);
      $("#stats").textContent = "Could not load latest block";
      $("#track").replaceChildren();
      $("#track").style.opacity = "1";
    }
  }
  function followsActive() {
    return active.op === mode && follow[mode];
  }
  $("#watch").onchange = () => {
    follow[mode] = $("#watch").checked;
    if (followsActive()) runLatest();
  };

  const lanes = [
    { name: "Memory", color: "memory" },
    { name: "CDN", color: "hit" },
    { name: "Origin", color: "pending" },
    { name: "Other", color: "other" },
  ];
  function lane(status) {
    if (status === "LOCAL") return 0;
    if (["HIT", "STALE", "REVALIDATED", "UPDATING"].includes(status)) return 1;
    if (["MISS", "EXPIRED", "BYPASS", "DYNAMIC"].includes(status)) return 2;
    return 3;
  }
  function miniPath(block) {
    if (!block.samples) return "—";
    const text = block.samples.join(" → ");
    const marks = block.samples
      .slice(0, 6)
      .map((status) => '<i class="swatch ' + lanes[lane(status)].color + '"></i>')
      .join("");
    return (
      '<span role="img" aria-label="' +
      text +
      '" title="' +
      text +
      '">' +
      marks +
      (block.samples.length > 6 ? "…" : "") +
      "</span>"
    );
  }
  function drawPath(steps, samples, track) {
    track.style.minWidth = steps.length * (steps.length > 6 ? 45 : 69) + "px";
    track.classList.toggle("dense", steps.length > 6);
    $("#walk").scrollLeft = 0;
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const rows = samples.some((s) => lane(s) === 3) ? 4 : 3;
    const height = 34 + 38 * rows;
    track.style.height = height + "px";
    svg.setAttribute("viewBox", "0 0 1000 " + height);
    svg.setAttribute("preserveAspectRatio", "none");
    const y = (i) => 51 + 38 * i;
    track.innerHTML = lanes
      .slice(0, rows)
      .map((l, i) => '<div class="rail ' + l.color + '" style="top:' + y(i) + 'px"><span>' + l.name + "</span></div>")
      .join("");
    track.append(svg);
    const dx = 1000 / steps.length;
    steps.forEach((step, i) => {
      const status = samples[i],
        color = lanes[lane(status)].color;
      const x = dx * (i + 0.5),
        yy = y(lane(status));
      const prefix =
        step.label?.replace("acct ", "a/").replace("stor ", "s/").replace("bytecode", "code") ||
        (step.kind === "s" ? "s/" : "") + (step.at.map((n) => n.toString(16)).join("") || "root");
      const label = document.createElement("span");
      label.className = "prefix";
      label.style.left = x / 10 + "%";
      label.textContent = prefix;
      track.append(label);
      const ms = i * Math.min(280, 1800 / steps.length);
      if (i) {
        const prev = y(lane(samples[i - 1]));
        const link = document.createElementNS(svg.namespaceURI, "path");
        link.setAttribute("d", `M${x - dx} ${prev} H${x - dx * 0.65} L${x - dx * 0.35} ${yy} H${x}`);
        link.setAttribute("class", color);
        link.setAttribute("pathLength", "1");
        link.style.animationDelay = Math.max(0, ms - 225) + "ms";
        svg.append(link);
      }
      const a = document.createElement("a");
      a.href = base + step.path;
      a.target = "_blank";
      a.rel = "noopener";
      a.className = color;
      a.style.cssText = "top:" + yy + "px;left:" + x / 10 + "%;animation-delay:" + ms + "ms";
      const details =
        prefix +
        " · " +
        status +
        " · " +
        step.hash.slice(0, 8) +
        "… · " +
        fmt(step.bytes) +
        " B · " +
        (step.nodes ? step.nodes + " nodes" : step.kind);
      a.setAttribute("aria-label", details);
      a.onmouseenter = a.onfocus = () => ($("#inspect").textContent = details);
      a.onmouseleave = a.onblur = () => ($("#inspect").textContent = "Hover or focus a tile for details");
      const glyph = document.createElement("div");
      glyph.className = "glyph";
      for (let j = 0; j < 25; j++) {
        const pixel = document.createElement("i");
        pixel.style.opacity = parseInt(step.hash[j], 16) > 7 ? 1 : 0.22;
        glyph.append(pixel);
      }
      const text = document.createElement("span");
      text.textContent = status;
      a.append(glyph, text);
      track.append(a);
    });
  }
  async function trace(block, probe = false, automatic = false) {
    if (!block) return;
    if (automatic && executing) return;
    executing = true;
    shownBlock = block;
    const token = ++sequence;
    const query = active;
    const context = "#" + fmt(block.number) + " · " + query.raw + " · " + query.address;
    const background = automatic && !!resultBlock;
    if (!background) {
      resultBlock = block;
      trust();
      $("#context").textContent = context;
      output("…");
    }
    const client = probe ? tileClient() : warm;
    const label = "#" + fmt(block.number);
    const track = $("#track");
    if (!background) track.style.opacity = ".3";
    $("#stats").textContent = label + " · " + (probe ? "checking CDN…" : "reading…");
    $("#inspect").textContent = "Hover or focus a tile for details";
    try {
      const result = query.spec
        ? await executeCall(block, query.spec, probe, token)
        : await client.key(block, query.key);
      if (token !== sequence) return;
      $("#context").textContent = context;
      resultBlock = block;
      trust();
      if (query.spec) {
        output(result.value, !!result.failed);
        $("#context").textContent += " · " + fmt(result.gas) + " gas";
        $("#value").title = result.raw;
      } else {
        $("#value").title = "";
        const v = result.raw ?? 0n;
        if (query.op === "storage") output("0x" + v.toString(16).padStart(64, "0"));
        else
          output(
            (v / 10n ** 18n).toLocaleString("en-US") +
              "." +
              String(v % 10n ** 18n)
                .padStart(18, "0")
                .replace(/0+$/, "")
                .padEnd(1, "0") +
              " ETH" +
              (result.raw === null ? " · account absent" : ""),
          );
      }
      const statuses = new Map(result.seen.map((f) => [f.hash, /^[A-Z_]+$/.test(f.cache) ? f.cache : "UNKNOWN"]));
      const samples = result.steps.map((step) => step.cache ?? statuses.get(step.hash) ?? "LOCAL");
      const hits = samples.filter((s) => s === "HIT").length;
      const local = samples.filter((s) => s === "LOCAL").length;
      drawPath(result.steps, samples, track);
      if (automatic) {
        block.samples = samples;
        table();
      }
      const count = result.seen.length;
      const bytes = result.seen.reduce((sum, f) => sum + f.bytes, 0);
      $("#stats").textContent =
        label +
        " · " +
        (count ? hits + "/" + count + " CDN hits" : "no requests") +
        " · " +
        local +
        " local · " +
        (bytes / 1024).toFixed(1) +
        " KiB fetched";
      if (warm.nodes.size > 8192) warm = tileClient();
    } catch (error) {
      if (token !== sequence) return;
      if (background) {
        $("#stats").textContent = label + " · refresh failed · " + error.message;
        return;
      }
      output(error.message, true);
      track.replaceChildren();
      $("#stats").textContent = label + " · read failed";
    } finally {
      if (token === sequence) {
        track.style.opacity = "1";
        executing = false;
        if (followsActive() && !paused && readTip && readTip.hash !== block.hash) trace(readTip, false, true);
      }
    }
  }
  $("#probe").onclick = () => trace(shownBlock || latest, true);
  $("#memory").onclick = () => trace(shownBlock || latest);

  async function display(head, replay = false) {
    $("#network").textContent = replay ? "↻ replay" : "● processing";
    displayed = head;
    trust();
    $("#number").textContent = fmt(head.number);
    $("#hash").textContent = "0x" + head.hash.slice(0, 14) + "…" + head.hash.slice(-8);
    $("#total").textContent = "";
    map();
    log(0);
    let b;
    if (replay) {
      b = head;
      for (let i = 1; i <= 2; i++) {
        await delay(400);
        log(i);
      }
    } else {
      log(1);
      await delay(320);
      log(2);
      b = await load(head);
    }
    await delay(340);
    log(3);
    if (!reduced.matches)
      for (let i = 0; i < 64; i += 2) {
        map(b, i);
        await delay(24);
      }
    map(b);
    log(4);
    $("#total").textContent = fmt(b.count) + " changed";
    if (!replay) {
      if (historyRows[0]?.hash !== b.parent) historyRows.length = 0;
      historyRows.unshift(b);
      historyRows.splice(7);
      latest = b;
      table();
    }
    $("#network").textContent = paused ? "Ⅱ paused" : "● live";
  }
  async function poll() {
    if (paused || busy || document.hidden) return;
    busy = true;
    try {
      const head = readTip;
      if (!head) return;
      if (!shownBlock || (followsActive() && shownBlock.hash !== head.hash)) trace(head, false, true);
      if (head.hash !== latest?.hash) await display(head);
      while (historyRows.length < 7 && !paused && head === readTip) {
        const prev = await load(await checkedHeader(historyRows.at(-1).parent));
        historyRows.push(prev);
        table();
      }
      $("#network").textContent = paused ? "Ⅱ paused" : "● live";
    } catch (e) {
      $("#network").textContent = "○ retrying";
      $("#info").textContent = e.message;
      if (stage < 4) $("#log").textContent = "Check interrupted · retrying";
    } finally {
      busy = false;
    }
  }
  $("#pause").onclick = () => {
    paused = !paused;
    $("#pause").innerHTML = "<kbd>[space]</kbd> " + (paused ? "resume" : "pause");
    $("#network").textContent = paused ? "Ⅱ paused" : "○ connecting";
    if (!paused) poll();
  };
  $("#replay").onclick = async () => {
    if (!latest || busy) return;
    busy = true;
    try {
      await display(latest, true);
    } finally {
      busy = false;
    }
  };
  $("#help").onclick = () => $("dialog").showModal();
  $("#close").onclick = () => $("dialog").close();
  document.onkeydown = (e) => {
    if (
      e.target.matches("input,textarea,select") ||
      (e.key === " " && e.target.matches("button,summary")) ||
      e.repeat ||
      $("dialog").open ||
      e.metaKey ||
      e.ctrlKey ||
      e.altKey
    )
      return;
    if (e.key === "/") {
      e.preventDefault();
      reader.querySelector("input:enabled").select();
      return;
    }
    const id = { " ": "pause", r: "replay", c: "probe", m: "memory", "?": "help" }[e.key];
    if (id) {
      e.preventDefault();
      $("#" + id).click();
    }
  };
  setInterval(() => {
    if (latest && !paused && !$("#network").textContent.includes("retrying"))
      $("#info").textContent = "Last block " + Math.max(0, Math.floor(Date.now() / 1000) - latest.timestamp) + "s ago";
  }, 500);
  function refreshRows() {
    const rows = $("tbody").rows;
    const labels = { verified: "✓ Verified", finalized: "✓ Finalized", pending: "· Pending", unknown: "· Unknown" };
    historyRows.forEach((block, i) => {
      const status = describeTrust(block);
      const row = rows[i];
      if (row.dataset.state !== status.state) {
        row.dataset.state = status.state;
        row.cells[5].textContent = labels[status.state];
      }
      row.cells[5].title = status.text;
    });
  }

  function metric(id, label, value) {
    const el = $(id);
    if (!label) {
      el.replaceChildren();
      return;
    }
    const name = document.createElement("span");
    name.textContent = label;
    const count = document.createElement("span");
    count.textContent = value;
    el.replaceChildren(name, count);
  }

  function trust() {
    if (displayed) {
      const { verified, finalized, state, text, ahead } = describeTrust(displayed);
      metric("#verified", verified != null && "✓ Committee verified", fmt(verified ?? 0));
      metric("#finalized", finalized != null && "✓ Finalized", fmt(finalized ?? 0));
      $("#verified").className = $("#finalized").className = "hit";
      const pending = state === "pending";
      metric(
        "#gap",
        pending ? "· Awaiting signature" : state === "unknown" ? text : "",
        pending ? ahead + (ahead === 1 ? " block" : " blocks") : "",
      );
    }
    if (resultBlock) {
      const { state, text } = describeTrust(resultBlock);
      $("#read-confidence").textContent = text;
      $("#read-confidence").className = state === "verified" || state === "finalized" ? "hit" : "pending";
    }
    refreshRows();
  }
  log(0);
  map();
  setInterval(() => {
    trust();
    if (readTip && (latest?.hash !== readTip.hash || historyRows.length < 7)) void poll();
  }, 3000);
  function showHead(head) {
    readTip = head;
    if (!paused && !document.hidden) {
      if (busy && !executing && (!shownBlock || (followsActive() && shownBlock.hash !== head.hash)))
        trace(head, false, true);
      void poll();
    }
  }
  return { showHead, refreshTrust: trust };
}
