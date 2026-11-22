"""Pick the demo's keys from the replay window's own state changes.

usage: python3 pick-keys.py <rpc-url> <first-block> <last-block> <out-dir>

Traces every block (prestateTracer, diffMode) and writes, one key per line
in ethlight-demo's format (`address` or `address:slot`):
- hot.txt: the 200 keys that changed in the most blocks, most first
  (120 storage slots, 80 accounts), so readers see new tiles every block;
- cold.txt: 300 accounts touched in exactly one block, the long tail.
"""
import json, random, sys, urllib.request
from collections import Counter

rpc, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
slots, accounts, touched = Counter(), Counter(), Counter()
for n in range(first, last + 1):
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "debug_traceBlockByNumber",
                       "params": [hex(n), {"tracer": "prestateTracer", "tracerConfig": {"diffMode": True}}]})
    req = urllib.request.Request(rpc, body.encode(), {"content-type": "application/json"})
    txs = json.load(urllib.request.urlopen(req, timeout=300))["result"]
    s, a, t = set(), set(), set()
    for tx in txs:
        r = tx["result"]
        for addr, acct in r["post"].items():
            if "balance" in acct or "nonce" in acct:
                a.add(addr)
            for k in acct.get("storage", {}):
                s.add(f"{addr}:{k}")
        t.update(r["pre"]) ; t.update(r["post"])
    slots.update(s); accounts.update(a); touched.update(t)
    print(n, len(s), "slots", len(a), "accounts", file=sys.stderr)

hot = [k for k, _ in slots.most_common(120)] + [k for k, _ in accounts.most_common(80)]
hot.sort(key=lambda k: -(slots[k] if ":" in k else accounts[k]))
once = sorted(a for a, c in touched.items() if c == 1)
cold = random.Random(0).sample(once, 300)
open(f"{out}/hot.txt", "w").write("\n".join(hot) + "\n")
open(f"{out}/cold.txt", "w").write("\n".join(cold) + "\n")
print(f"hot: top slot changed in {slots.most_common(1)[0][1]} blocks, 120th in {slots.most_common(120)[-1][1]}; "
      f"top account {accounts.most_common(1)[0][1]}, 80th {accounts.most_common(80)[-1][1]}; "
      f"{len(once)} accounts touched once")
