// Rubik's Cube solver: Kociemba's two-phase algorithm with an exhaustive, node-budgeted search.
//
// Phase 1 brings the cube into the subgroup <U, D, R2, F2, L2, B2> (all orientations zero and the
// four middle-layer edges in the middle layer), searching on the coordinates twist (3^7), flip
// (2^11) and slice (C(12,4)). Phase 2 finishes inside the subgroup on the coordinates corner
// permutation (8!), U/D-edge permutation (8!) and slice permutation (4!). Every coordinate is
// exact (no parity is folded away), each has a move table built from a representative cubie, and
// each search prunes with breadth-first distances of coordinate pairs, so every bound used is
// admissible. The same cube is attacked from three axis views and as its own inverse; the best
// solution found wins. All budgets are counted in search nodes, never by the clock, and no
// randomness is used, so two executions write the same bytes.
//
// Input/output follow the competition: /input/<id>/cube.txt holds the 54-letter facelet string
// (faces U, R, F, D, L, B), the answer goes to /output/<id>/solution.txt as space-separated moves
// in the half-turn metric. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the directories, as
// the kit's starter does, for local runs.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- cubie model
// Corners URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; edges UR, UF, UL, UB, DR, DF, DL, DB, FR, FL,
// BL, BR. A move is face * 3 + power (0 clockwise, 1 half, 2 counter-clockwise), faces in the
// order U, R, F, D, L, B. Applying move m to a state s gives s * m: the cubie that lands on
// position i is the one that was on position m.cp[i] / m.ep[i], with m's orientation added.

const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

function applyMove(cp, co, ep, eo, m) {
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { const f = m.cp[i]; ncp[i] = cp[f]; nco[i] = co[f] + m.co[i]; if (nco[i] >= 3) nco[i] -= 3; }
  for (let i = 0; i < 12; i++) { const f = m.ep[i]; nep[i] = ep[f]; neo[i] = eo[f] ^ m.eo[i]; }
  return [ncp, nco, nep, neo];
}

// The 18 moves as cubies, built by repeating the six face turns.
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  for (let p = 0; p < 3; p++) {
    const [cp, co, ep, eo] = applyMove(cur.cp, cur.co, cur.ep, cur.eo, BASIC[f]);
    cur = { cp, co, ep, eo };
    MOVES.push(cur);
  }
}

// Facelet string -> cubie. The facelet tables name, for each cubie position, its facelets in
// (primary, second, third) order; the primary face of a corner is its U/D face, of an edge its
// U/D face if it has one, else its F/B face.
const F = (face, n) => 9 * face + n - 1;
const CORNER_FACELET = [
  [F(0, 9), F(1, 1), F(2, 3)], [F(0, 7), F(2, 1), F(4, 3)], [F(0, 1), F(4, 1), F(5, 3)], [F(0, 3), F(5, 1), F(1, 3)],
  [F(3, 3), F(2, 9), F(1, 7)], [F(3, 1), F(4, 9), F(2, 7)], [F(3, 7), F(5, 9), F(4, 7)], [F(3, 9), F(1, 9), F(5, 7)],
];
const EDGE_FACELET = [
  [F(0, 6), F(1, 2)], [F(0, 8), F(2, 2)], [F(0, 4), F(4, 2)], [F(0, 2), F(5, 2)],
  [F(3, 6), F(1, 8)], [F(3, 2), F(2, 8)], [F(3, 4), F(4, 8)], [F(3, 8), F(5, 8)],
  [F(2, 6), F(1, 4)], [F(2, 4), F(4, 6)], [F(5, 6), F(4, 4)], [F(5, 4), F(1, 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const FACE_LETTERS = 'URFDLB';

function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const a = s[CORNER_FACELET[i][ori]], b = s[CORNER_FACELET[i][(ori + 1) % 3]], c = s[CORNER_FACELET[i][(ori + 2) % 3]];
    cp[i] = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === c);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function inverseCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const Cnk = (n, k) => (k < 0 || k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k]));

function getTwist(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function setTwist(co, idx) { let sum = 0; for (let i = 6; i >= 0; i--) { co[i] = idx % 3; sum += co[i]; idx = (idx / 3) | 0; } co[7] = (3 - (sum % 3)) % 3; }

function getFlip(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function setFlip(eo, idx) { let sum = 0; for (let i = 10; i >= 0; i--) { eo[i] = idx % 2; sum += eo[i]; idx >>= 1; } eo[11] = (2 - (sum % 2)) % 2; }

// Which positions hold the four slice edges (cubies 8..11), as a combination rank in 0..494.
// The solved arrangement {8,9,10,11} ranks 494.
function getSlice(ep) {
  let idx = 0, seen = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { seen++; idx += Cnk(i, seen); }
  return idx;
}
function setSlice(ep, idx) {
  // Positions of the slice edges, chosen by unranking; the other positions take the U/D edges
  // in order. Only the occupied set matters for the coordinate.
  const pos = [];
  let rest = idx;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (Cnk(p + 1, k) <= rest) p++;
    pos.push(p); rest -= Cnk(p, k);
  }
  pos.reverse();
  let s = 8, u = 0;
  const inSlice = new Set(pos);
  for (let i = 0; i < 12; i++) ep[i] = inSlice.has(i) ? s++ : u++;
}
const SLICE_HOME = 494;

function permIndex(perm, n) {
  let idx = 0;
  for (let i = 0; i < n - 1; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (perm[j] < perm[i]) smaller++;
    idx = idx * (n - i) + smaller;
  }
  return idx;
}
function permFromIndex(perm, n, idx) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const w = FACT[n - 1 - i];
    const k = (idx / w) | 0;
    idx -= k * w;
    perm[i] = avail.splice(k, 1)[0];
  }
}

function getCornerPerm(cp) { return permIndex(cp, 8); }
function setCornerPerm(cp, idx) { permFromIndex(cp, 8, idx); }

function getUDPerm(ep) { return permIndex(ep.slice(0, 8), 8); }
function setUDPerm(ep, idx) { const p = new Array(8); permFromIndex(p, 8, idx); for (let i = 0; i < 8; i++) ep[i] = p[i]; for (let i = 8; i < 12; i++) ep[i] = i; }

function getSlicePerm(ep) { return permIndex(ep.slice(8, 12).map((v) => v - 8), 4); }
function setSlicePerm(ep, idx) { const p = new Array(4); permFromIndex(p, 4, idx); for (let i = 0; i < 8; i++) ep[i] = i; for (let i = 0; i < 4; i++) ep[8 + i] = p[i] + 8; }

// ---------------------------------------------------------------- tables
// A coordinate's move table: for every value, a representative cubie is set, each of the 18
// moves applied, and the new coordinate read back.
function buildMoveTable(size, setFn, getFn) {
  const table = new Uint16Array(size * 18);
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let idx = 0; idx < size; idx++) {
    cp.fill(0); co.fill(0); ep.fill(0); eo.fill(0);
    for (let i = 0; i < 8; i++) cp[i] = i;
    for (let i = 0; i < 12; i++) ep[i] = i;
    setFn({ cp, co, ep, eo }, idx);
    for (let m = 0; m < 18; m++) {
      const [ncp, nco, nep, neo] = applyMove(cp, co, ep, eo, MOVES[m]);
      table[idx * 18 + m] = getFn({ cp: ncp, co: nco, ep: nep, eo: neo });
    }
  }
  return table;
}

// Breadth-first distances over a pair of coordinates driven by two move tables.
function buildPruning(sizeA, sizeB, tableA, tableB, moves, startA, startB) {
  const dist = new Int8Array(sizeA * sizeB).fill(-1);
  let frontier = [startA * sizeB + startB];
  dist[frontier[0]] = 0;
  let depth = 0;
  while (frontier.length > 0) {
    depth++;
    const next = [];
    for (const cur of frontier) {
      const a = (cur / sizeB) | 0, b = cur % sizeB;
      for (const m of moves) {
        const na = tableA[a * 18 + m], nb = tableB[b * 18 + m];
        const ni = na * sizeB + nb;
        if (dist[ni] === -1) { dist[ni] = depth; next.push(ni); }
      }
    }
    frontier = next;
  }
  return dist;
}

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U*, D*, R2, F2, L2, B2

let twistMove, flipMove, sliceMove, cornerMove, udMove, slicePermMove;
let prunTwist, prunFlip, prunCorner, prunUD;

function initTables() {
  twistMove = buildMoveTable(2187, (c, i) => setTwist(c.co, i), (c) => getTwist(c.co));
  flipMove = buildMoveTable(2048, (c, i) => setFlip(c.eo, i), (c) => getFlip(c.eo));
  sliceMove = buildMoveTable(495, (c, i) => setSlice(c.ep, i), (c) => getSlice(c.ep));
  cornerMove = buildMoveTable(40320, (c, i) => setCornerPerm(c.cp, i), (c) => getCornerPerm(c.cp));
  udMove = buildMoveTable(40320, (c, i) => setUDPerm(c.ep, i), (c) => getUDPerm(c.ep));
  slicePermMove = buildMoveTable(24, (c, i) => setSlicePerm(c.ep, i), (c) => getSlicePerm(c.ep));
  prunTwist = buildPruning(2187, 495, twistMove, sliceMove, ALL_MOVES, 0, SLICE_HOME);
  prunFlip = buildPruning(2048, 495, flipMove, sliceMove, ALL_MOVES, 0, SLICE_HOME);
  prunCorner = buildPruning(40320, 24, cornerMove, slicePermMove, PHASE2_MOVES, 0, 0);
  prunUD = buildPruning(40320, 24, udMove, slicePermMove, PHASE2_MOVES, 0, 0);
}

// ---------------------------------------------------------------- search
// Move axes: faces U and D share an axis, as do R/L and F/B. Within one axis the face turns
// commute, so a shortest solution never turns the lower face of an axis right after the higher
// one, and never repeats a face: the searches skip those moves, which prunes the tree without
// losing any shortest solution.
const FACE_OF = (m) => (m / 3) | 0;
const AXIS_OF = (m) => FACE_OF(m) % 3;
function moveAllowed(m, prev) {
  if (prev < 0) return true;
  const f = FACE_OF(m), pf = FACE_OF(prev);
  if (f === pf) return false;
  if (AXIS_OF(m) === AXIS_OF(prev) && f < pf) return false;
  return true;
}

// Work is budgeted in nodes: `used` counts every node either search visits, and a search
// stops at its deadline (an absolute node count). Nothing reads the clock, so the work a run
// does, and the answers it writes, are the same on every execution.
class Budget {
  constructor(limit) { this.limit = limit; this.used = 0; }
  spend(deadline) { this.used++; return this.used <= deadline && this.used <= this.limit; }
}

const path1 = new Int16Array(32);
const path2 = new Int16Array(32);

// Phase 2: IDA* on (cornerPerm, udPerm, slicePerm) inside the subgroup.
function dfs2(cp, ud, sp, depth, prev, len2, budget, deadline) {
  if (!budget.spend(deadline)) return -1;
  if (cp === 0 && ud === 0 && sp === 0) return len2;
  if (depth <= 0) return -1;
  const h = Math.max(prunCorner[cp * 24 + sp], prunUD[ud * 24 + sp]);
  if (h > depth) return -1;
  const kids = [];
  for (const m of PHASE2_MOVES) {
    if (!moveAllowed(m, prev)) continue;
    const ncp = cornerMove[cp * 18 + m], nud = udMove[ud * 18 + m], nsp = slicePermMove[sp * 18 + m];
    const nh = Math.max(prunCorner[ncp * 24 + nsp], prunUD[nud * 24 + nsp]);
    if (nh > depth - 1) continue;
    kids.push([nh, m, ncp, nud, nsp]);
  }
  kids.sort((a, b) => a[0] - b[0]);
  for (const [, m, ncp, nud, nsp] of kids) {
    path2[len2] = m;
    const r = dfs2(ncp, nud, nsp, depth - 1, m, len2 + 1, budget, deadline);
    if (r >= 0) return r;
    if (budget.used > deadline || budget.used > budget.limit) return -1;
  }
  return -1;
}

// Try phase 2 with iterative deepening from the state's own lower bound up to `limit` moves.
function solvePhase2(cp, ud, sp, limit, prev, budget, deadline) {
  const h = Math.max(0, prunCorner[cp * 24 + sp], prunUD[ud * 24 + sp]);
  for (let d = h; d <= limit; d++) {
    const r = dfs2(cp, ud, sp, d, prev, 0, budget, deadline);
    if (r >= 0) return r;
    if (budget.used > deadline || budget.used > budget.limit) return -1;
  }
  return -1;
}

// Phase 1: DFS to exactly `depth` moves. At the full depth, with the phase-1 coordinates
// solved, the position is replayed on cubies and phase 2 is attempted with up to `p2limit`
// moves. In collect mode every such completion is tried and the best total kept in `out`;
// otherwise the search stops at the first completed solution. A shortest solution always
// has a split of this shape for some (total, depth) pair, so trying the pairs in a good
// order loses nothing that the budgets would have reached anyway.
function dfs1(cube, tw, fl, sl, depth, prev, len1, p2limit, budget, deadline, out, collect) {
  if (!budget.spend(deadline)) return false;
  if (depth === 0) {
    if (tw !== 0 || fl !== 0 || sl !== SLICE_HOME) return false;
    let state = [cube.cp, cube.co, cube.ep, cube.eo];
    for (let i = 0; i < len1; i++) state = applyMove(state[0], state[1], state[2], state[3], MOVES[path1[i]]);
    // In collect mode each phase-2 attempt gets only a small sub-deadline and only the
    // first few dozen completions are tried: a completion whose phase 2 is expensive is
    // not worth starving the rest of the tree for.
    if (collect) {
      out.tries = (out.tries ?? 0) + 1;
      if (out.tries > 300) return false;
    }
    const p2deadline = collect ? Math.min(deadline, budget.used + 40000) : deadline;
    const r = solvePhase2(getCornerPerm(state[0]), getUDPerm(state[2]), getSlicePerm(state[2]), p2limit, prev, budget, p2deadline);
    if (r < 0) return false;
    const total = len1 + r;
    if (out.moves === undefined || total < out.moves.length) {
      out.moves = Array.from(path1.slice(0, len1)).concat(Array.from(path2.slice(0, r)));
    }
    return !collect;
  }
  const h = Math.max(prunTwist[tw * 495 + sl], prunFlip[fl * 495 + sl]);
  if (h > depth) return false;
  // Visit children in order of their own lower bound: completions are found far sooner.
  const kids = [];
  for (let m = 0; m < 18; m++) {
    if (!moveAllowed(m, prev)) continue;
    const ntw = twistMove[tw * 18 + m], nfl = flipMove[fl * 18 + m], nsl = sliceMove[sl * 18 + m];
    const nh = Math.max(prunTwist[ntw * 495 + nsl], prunFlip[nfl * 495 + nsl]);
    if (nh > depth - 1) continue;
    kids.push([nh, m, ntw, nfl, nsl]);
  }
  kids.sort((a, b) => a[0] - b[0]);
  for (const [, m, ntw, nfl, nsl] of kids) {
    path1[len1] = m;
    if (dfs1(cube, ntw, nfl, nsl, depth - 1, m, len1 + 1, p2limit, budget, deadline, out, collect)) return true;
    if (budget.used > deadline || budget.used > budget.limit) return false;
  }
  return false;
}

// Phase A of an attack on one view: find a first solution. Phase-1 depths rise from the
// lower bound, each searched in collect mode with a generous phase-2 limit, so the first
// depth that completes at all yields several candidate totals; if that depth's phase 2
// looks long, the next depth is collected too, since a longer phase 1 often buys a much
// shorter phase 2. Returns { moves, d1 } or null.
function solveViewA(cube, budget, deadline) {
  const tw = getTwist(cube.co), fl = getFlip(cube.eo), sl = getSlice(cube.ep);
  const lb = Math.max(prunTwist[tw * 495 + sl], prunFlip[fl * 495 + sl]);
  let best = null;
  let bestD1 = -1;
  for (let d1 = lb; d1 <= 14; d1++) {
    const out = {};
    const dl = Math.min(deadline, budget.used + 600000);
    dfs1(cube, tw, fl, sl, d1, -1, 0, 16, budget, dl, out, true);
    if (out.moves !== undefined) {
      if (best === null || out.moves.length < best.length) { best = out.moves; bestD1 = d1; }
      if (best.length <= d1 + 11) break; // phase 2 was already short; deeper phase 1 rarely pays
    }
    if (budget.used >= deadline) break;
    if (best !== null && d1 >= bestD1 + 1) break;
  }
  return best === null ? null : { moves: best, d1: bestD1 };
}

// Phase B: try totals just below the incumbent, over a window of phase-1 depths around the
// one that produced it, each pair under its own node cap, stopping after three consecutive
// totals bring no improvement.
function improveView(cube, best, bestD1, budget, deadline) {
  const tw = getTwist(cube.co), fl = getFlip(cube.eo), sl = getSlice(cube.ep);
  const lb = Math.max(prunTwist[tw * 495 + sl], prunFlip[fl * 495 + sl]);
  let fails = 0;
  while (fails < 2 && budget.used < deadline) {
    const d = best.length - 1;
    if (d < lb + 4) break;
    let improved = false;
    // Every phase-1 depth that could fit this total, nearest the incumbent's first.
    const d1s = [];
    for (let d1 = Math.max(lb, d - 16); d1 <= Math.min(d, 13); d1++) d1s.push(d1);
    d1s.sort((a, b) => Math.abs(a - bestD1) - Math.abs(b - bestD1));
    for (const d1 of d1s) {
      const out = {};
      const dl = Math.min(deadline, budget.used + 80000);
      if (dfs1(cube, tw, fl, sl, d1, -1, 0, d - d1, budget, dl, out, false)) {
        best = out.moves;
        bestD1 = d1;
        improved = true;
        break;
      }
      if (budget.used >= deadline) return best;
    }
    if (!improved) fails++;
  }
  return best;
}
// ---------------------------------------------------------------- views
// Whole-cube rotations, built from the 3D position and normal of every facelet. A rotation
// permutes the facelets; a move made on the rotated cube maps back to the move that turns the
// face the rotation came from, with the same power.
function faceletFrame() {
  // Per face: position (x, y, z) and normal of facelet (row, col), rows and columns as drawn
  // on the net in the cube notation (U up, F at the bottom of U's picture, F at the top of D's).
  const defs = [
    (r, c) => [[c - 1, 1, r - 1], [0, 1, 0]],   // U
    (r, c) => [[1, 1 - r, 1 - c], [1, 0, 0]],   // R
    (r, c) => [[c - 1, 1 - r, 1], [0, 0, 1]],   // F
    (r, c) => [[c - 1, -1, 1 - r], [0, -1, 0]], // D
    (r, c) => [[-1, 1 - r, c - 1], [-1, 0, 0]], // L
    (r, c) => [[1 - c, 1 - r, -1], [0, 0, -1]], // B
  ];
  const pos = [], nor = [];
  for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
    const [p, n] = defs[f](r, c);
    pos.push(p); nor.push(n);
  }
  return { pos, nor };
}

const ROTATIONS = [
  (v) => v,                            // U/D stays the phase-1 axis
  (v) => [-v[1], v[0], v[2]],          // about the F/B axis: R/L becomes the axis
  (v) => [v[0], -v[2], v[1]],          // about the R/L axis: F/B becomes the axis
];

function rotationMaps(rot) {
  const { pos, nor } = faceletFrame();
  const key = (p, n) => p.join(',') + '|' + n.join(',');
  const indexOf = new Map();
  for (let i = 0; i < 54; i++) indexOf.set(key(pos[i], nor[i]), i);
  const perm = new Array(54); // perm[i] = where facelet i lands
  for (let i = 0; i < 54; i++) perm[i] = indexOf.get(key(rot(pos[i]), rot(nor[i])));
  const faceNormal = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
  const faceBack = new Array(6); // rotated-frame face -> the original face it came from
  for (let f = 0; f < 6; f++) {
    const n = rot(faceNormal[f]);
    faceBack[faceNormal.findIndex((g) => g[0] === n[0] && g[1] === n[1] && g[2] === n[2])] = f;
  }
  return { perm, faceBack };
}

function rotateString(s, perm) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}

function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    const power = m % 3;
    out.push(FACE_OF(m) * 3 + (power === 1 ? 1 : 2 - power));
  }
  return out;
}

// Merge neighbouring turns of one face (a phase boundary can split one turn into two tokens).
function normalize(moves) {
  const stack = [];
  for (const m of moves) {
    const f = FACE_OF(m);
    let q = (m % 3) + 1; // quarter turns, 1..3
    if (stack.length > 0 && FACE_OF(stack[stack.length - 1]) === f) {
      q = (q + (stack.pop() % 3) + 1) % 4;
      if (q === 0) continue;
      stack.push(f * 3 + q - 1);
    } else stack.push(m);
  }
  return stack;
}

const moveName = (m) => FACE_LETTERS[FACE_OF(m)] + ['', '2', "'"][m % 3];

// Fallback: collect-mode phase-1 searches at rising depths on the plain view, with
// generous per-depth deadlines. Some cube in every hundred is hard for the budgeted
// passes; this direct sweep is the guarantee that it still gets an answer.
function fallbackSolve(cube, budget) {
  const tw = getTwist(cube.co), fl = getFlip(cube.eo), sl = getSlice(cube.ep);
  const lb = Math.max(prunTwist[tw * 495 + sl], prunFlip[fl * 495 + sl]);
  for (let d1 = lb; d1 <= 13; d1++) {
    const out = {};
    const dl = Math.min(budget.limit, budget.used + 2000000);
    dfs1(cube, tw, fl, sl, d1, -1, 0, 18, budget, dl, out, true);
    if (out.moves !== undefined) return out.moves;
    if (budget.used >= budget.limit) return null;
  }
  return null;
}

// Solve one facelet string. The cube is attacked from three axis views, each as the cube
// and as its inverse, under one shared node budget. First every view gets a light Phase A
// run; then the views that produced the shortest solutions get deep Phase B improvement
// runs, most promising first. The shortest solution found wins.
function solveCube(facelets) {
  const base = fromFacelets(facelets);
  if (base.cp.every((v, i) => v === i) && base.ep.every((v, i) => v === i) &&
      base.co.every((v) => v === 0) && base.eo.every((v) => v === 0)) return [];
  const budget = new Budget(4500000);
  const pass1Cap = 900000; // pass 1 stays under this
  const softCap = 1800000; // pass 2 may spend up to this; above it is the fallback's reserve
  const views = [];
  for (const rot of ROTATIONS) views.push(rotationMaps(rot));
  const toOriginal = (cand) => {
    let moves = cand.inv ? invertMoves(cand.moves) : cand.moves;
    if (cand.v !== 0) moves = moves.map((m) => views[cand.v].faceBack[FACE_OF(m)] * 3 + (m % 3));
    return normalize(moves);
  };
  // Pass 1: a light Phase A per view, stopping early once a good candidate exists.
  const cands = [];
  let pass1Best = Infinity;
  for (let v = 0; v < views.length; v++) {
    const { perm } = views[v];
    const rotated = v === 0 ? base : fromFacelets(rotateString(facelets, perm));
    for (const inv of [false, true]) {
      if (budget.used >= pass1Cap) break;
      if (pass1Best <= 19 && cands.length >= 3) break;
      const target = inv ? inverseCube(rotated) : rotated;
      const tw = getTwist(target.co), fl = getFlip(target.eo), sl = getSlice(target.ep);
      const lb = Math.max(prunTwist[tw * 495 + sl], prunFlip[fl * 495 + sl]);
      const deadline = Math.min(pass1Cap, budget.used + 300000);
      const sol = solveViewA(target, budget, deadline);
      if (sol !== null) {
        const cand = { v, inv, target, moves: sol.moves, d1: sol.d1, lb };
        cand.final = toOriginal(cand);
        if (cand.final.length < pass1Best) pass1Best = cand.final.length;
        cands.push(cand);
      }
    }
  }
  if (cands.length === 0) {
    const sol = fallbackSolve(base, budget);
    return sol === null ? null : normalize(sol);
  }
  let best = null;
  for (const cand of cands) {
    const moves = toOriginal(cand);
    cand.final = moves;
    if (best === null || moves.length < best.length) best = moves;
  }
  if (best.length <= 16) return best;
  // Pass 2: deep improvement on the most promising views first.
  cands.sort((a, b) => a.final.length - b.final.length || a.lb - b.lb);
  for (const cand of cands.slice(0, 4)) {
    if (best.length <= 16 || budget.used >= softCap) break;
    const deadline = Math.min(softCap, budget.used + 600000);
    const improved = improveView(cand.target, cand.moves, cand.d1, budget, deadline);
    const moves = toOriginal({ ...cand, moves: improved });
    if (moves.length < best.length) best = moves;
  }
  return best;
}

// ---------------------------------------------------------------- main
initTables();
for (const id of readdirSync(INPUT).sort()) {
  const facelets = readFileSync(join(INPUT, id, 'cube.txt'), 'utf8').trim();
  const moves = solveCube(facelets) ?? [];
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
}
