import type { Block } from "./client.ts";

// Heights alone cannot establish the status of a block on a competing fork.
function covers(anchor: Block | undefined, b: Block, headers: Map<string, Block>) {
  for (let i = 0; anchor && anchor.number >= b.number && i <= headers.size; i++) {
    if (anchor.hash === b.hash) return true;
    anchor = headers.get(anchor.parent);
  }
  return false;
}

export function verification(
  b: Block,
  signed: Block | undefined,
  finalized: Block | undefined,
  headers: Map<string, Block>,
  ahead: number | undefined,
  warning: string,
) {
  if (warning) return { state: "unknown", text: warning };
  const heights = { verified: signed?.number, finalized: finalized?.number };
  if (covers(finalized, b, headers)) return { ...heights, state: "finalized", text: "Finalized" };
  if (covers(signed, b, headers)) return { ...heights, state: "verified", text: "Committee verified" };
  if (signed && ahead !== undefined && ahead > 0)
    return {
      ...heights,
      state: "pending",
      ahead,
      text: `${ahead} block${ahead === 1 ? "" : "s"} ahead of committee verification`,
    };
  return { ...heights, state: "unknown", text: "Block not linked to a verified head" };
}
