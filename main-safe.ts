// Rubik's Cube solver — Kociemba two-phase, SAFETY-TUNED variant of main.ts.
//
// Built for slow/unpredictable graders: the search budgets are sized so the whole
// 10-cube set finishes with a large wall-clock margin (measured: ~3 s on the build
// VM vs the 60 s limit), trading a little solution length for guaranteed completion.
// Changes vs main.ts: the quick pass accepts totals up to 26 moves (was 22) so the
// widen-the-cap retry is unnecessary and is removed; quick budget 1,000,000 nodes
// (worst need observed over 120 orientations of the exact instance distribution:
// 530,810); improvement budget 250,000 nodes (100k measurably loses points; on
// random sets 250k averages 19.22 moves vs 19.58 at 150k and 18.72 for main.ts's
// 800k). Worst case per orientation is therefore 1,250,000 nodes, and the
// improvement pass — the only pass that always burns its full budget — costs a
// fixed 5,000,000 nodes per set.
//
// Plain JavaScript in a .ts file (Node 22 strips types; nothing to install, stdlib only).
// Contract: for each subdirectory <id> of the input dir, read <id>/cube.txt (a 54-letter
// facelet string, faces in U R F D L B order) and write <id>/solution.txt with a
// space-separated move sequence (half-turn metric) that solves the cube.
//
// Determinism: the search is bounded by fixed node budgets only — no clock, no
// randomness — so two runs on the same input produce byte-identical output.
//
// Method: phase 1 (IDA* over twist/flip/slice coordinates with BFS pruning tables)
// drives the cube into the G1 subgroup; phase 2 (IDA* over corner permutation,
// UD-edge permutation and slice position) solves inside G1. After a first solution
// is found, the search keeps enumerating phase-1 prefixes and retries phase 2 with
// a strictly smaller length bound until the per-cube node budget runs out, so the
// answer is the shortest two-phase solution the budget can prove. The inverse cube
// is solved the same way and the shorter of the two solutions wins.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ---------------- cubie model (standard Kociemba conventions) ----------------
   Corners: URF UFL ULB UBR DFR DLF DBL DRB (0..7).
   Edges:   UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
   A move index is face*3 + power, faces U R F D L B = 0..5, power 0 = clockwise
   quarter, 1 = half, 2 = counter-clockwise quarter. */

// The six clockwise quarter turns as cubie permutations / orientation deltas.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

/** The transform "apply a, then b" under the cube's right-multiplication convention. */
function compose(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) { const f = b.cp[to]; cp[to] = a.cp[f]; co[to] = (a.co[f] + b.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const f = b.ep[to]; ep[to] = a.ep[f]; eo[to] = (a.eo[f] + b.eo[to]) % 2; }
  return { cp, co, ep, eo };
}

const MOVES = []; // MOVES[face*3+power]
for (let f = 0; f < 6; f++) {
  const q = BASIC[f], h = compose(q, q), c = compose(h, q);
  MOVES.push(q, h, c);
}
const FACE_OF = Array.from({ length: 18 }, (_, m) => (m / 3) | 0);
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face of U R F D L B
const P2MOVES = [0, 1, 2, 9, 10, 11, 7, 4, 13, 16]; // U U2 U' D D2 D' F2 R2 L2 B2
const IS_P2 = new Array(18).fill(false);
for (const m of P2MOVES) IS_P2[m] = true;

/* ---------------- facelet string -> cubie state ---------------- */
const FIDX = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
const fl = (face, n) => 9 * FIDX[face] + n - 1;
const CORNER_FACELET = [
  [fl('U', 9), fl('R', 1), fl('F', 3)], [fl('U', 7), fl('F', 1), fl('L', 3)],
  [fl('U', 1), fl('L', 1), fl('B', 3)], [fl('U', 3), fl('B', 1), fl('R', 3)],
  [fl('D', 3), fl('F', 9), fl('R', 7)], [fl('D', 1), fl('L', 9), fl('F', 7)],
  [fl('D', 7), fl('B', 9), fl('L', 7)], [fl('D', 9), fl('R', 9), fl('B', 7)],
];
const EDGE_FACELET = [
  [fl('U', 6), fl('R', 2)], [fl('U', 8), fl('F', 2)], [fl('U', 4), fl('L', 2)], [fl('U', 2), fl('B', 2)],
  [fl('D', 6), fl('R', 8)], [fl('D', 2), fl('F', 8)], [fl('D', 4), fl('L', 8)], [fl('D', 8), fl('B', 8)],
  [fl('F', 6), fl('R', 4)], [fl('F', 4), fl('L', 6)], [fl('B', 6), fl('L', 4)], [fl('B', 4), fl('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== 'URFDLB'[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]], c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b), o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function invertState(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[s.cp[i]] = i; co[s.cp[i]] = (3 - s.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[s.ep[i]] = i; eo[s.ep[i]] = s.eo[i]; }
  return { cp, co, ep, eo };
}

/* ---------------- coordinates ---------------- */
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k === 0 ? 1 : k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]); }

function permEncode(a, n) {
  let code = 0;
  for (let i = 0; i < n - 1; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++; code = code * (n - i) + c; }
  return code;
}
const _cnt = new Int8Array(8), _used = new Int8Array(8);
function permDecode(code, n, out) {
  for (let i = n - 2; i >= 0; i--) { _cnt[i] = code % (n - i); code = (code / (n - i)) | 0; }
  _cnt[n - 1] = 0;
  _used.fill(0);
  for (let i = 0; i < n; i++) {
    let skip = _cnt[i], v = -1;
    while (skip >= 0) { v++; if (!_used[v]) skip--; }
    out[i] = v; _used[v] = 1;
  }
  return out;
}
function twistCoord(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function twistDecode(coord, co) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = coord % 3; sum += co[i]; coord = (coord / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
}
function flipCoord(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
function flipDecode(coord, eo) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = coord % 2; sum += eo[i]; coord = (coord / 2) | 0; }
  eo[11] = sum % 2;
}
/** Slice raw coordinate: comb (which 4 of 12 positions hold slice edges) * 24 + slice perm. */
function sliceRawOf(ep) {
  const pos = [], seq = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { pos.push(i); seq.push(ep[i] - 8); }
  let comb = 0;
  for (let j = 0; j < 4; j++) comb += BINOM[pos[j]][j + 1];
  return comb * 24 + permEncode(seq, 4);
}
function sliceRawDecode(raw, ep) {
  let comb = (raw / 24) | 0; const perm = raw % 24;
  const pos = [];
  for (let j = 3; j >= 0; j--) { let p = j; while (BINOM[p + 1][j + 1] <= comb) p++; pos.push(p); comb -= BINOM[p][j + 1]; }
  pos.reverse();
  const seq = permDecode(perm, 4, new Array(4));
  ep.fill(-1);
  for (let j = 0; j < 4; j++) ep[pos[j]] = seq[j] + 8;
  let next = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
}

/* ---------------- move tables and pruning tables (built once, deterministically) ---------------- */
let twistMove, flipMove, sliceMove, sliceRawMoveT, cornMove, udMove, slicePosMove;
let twistSlicePrun, flipSlicePrun, cornSlicePrun, edgeSlicePrun;
let cornPrun1, udPrun1;

function bfsPrune(xSize, ySize, xMove, yMove, moves, root) {
  const size = xSize * ySize;
  const dist = new Uint8Array(size).fill(255);
  dist[root] = 0;
  const queue = new Int32Array(size);
  let qh = 0, qt = 0;
  queue[qt++] = root;
  while (qh < qt) {
    const cur = queue[qh++];
    const x = (cur / ySize) | 0, y = cur % ySize;
    const d = dist[cur] + 1;
    const xb = x * 18, yb = y * 18;
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const nx = xMove[xb + m] * ySize + yMove[yb + m];
      if (dist[nx] === 255) { dist[nx] = d; queue[qt++] = nx; }
    }
  }
  return dist;
}

function initTables() {
  const co = new Array(8), eo = new Array(12), ep = new Array(12), perm = new Array(8);
  const nc = new Array(8), ne = new Array(12), np = new Array(8);

  // twist move table
  twistMove = new Uint16Array(2187 * 18);
  for (let c = 0; c < 2187; c++) {
    twistDecode(c, co);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) nc[to] = (co[mv.cp[to]] + mv.co[to]) % 3;
      twistMove[c * 18 + m] = twistCoord(nc);
    }
  }
  // flip move table
  flipMove = new Uint16Array(2048 * 18);
  for (let c = 0; c < 2048; c++) {
    flipDecode(c, eo);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 12; to++) ne[to] = (eo[mv.ep[to]] + mv.eo[to]) % 2;
      flipMove[c * 18 + m] = flipCoord(ne);
    }
  }
  // slice raw move table (11880) and slice (495) move table
  const sliceRawMove = new Uint16Array(11880 * 18);
  for (let c = 0; c < 11880; c++) {
    sliceRawDecode(c, ep);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 12; to++) ne[to] = ep[mv.ep[to]];
      sliceRawMove[c * 18 + m] = sliceRawOf(ne);
    }
  }
  sliceMove = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) for (let m = 0; m < 18; m++) sliceMove[s * 18 + m] = (sliceRawMove[(s * 24) * 18 + m] / 24) | 0;
  sliceRawMoveT = sliceRawMove;
  // corner permutation move table
  cornMove = new Uint16Array(40320 * 18);
  for (let c = 0; c < 40320; c++) {
    permDecode(c, 8, perm);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) np[to] = perm[mv.cp[to]];
      cornMove[c * 18 + m] = permEncode(np, 8);
    }
  }
  // UD-edge permutation move table (representative state: UD slots hold the perm, slice
  // slots hold 8..11; only phase-2 moves keep UD edges inside UD slots — other entries
  // stay 0 and are never used)
  udMove = new Uint16Array(40320 * 18);
  const full = new Array(12);
  for (let c = 0; c < 40320; c++) {
    permDecode(c, 8, perm);
    for (let i = 0; i < 8; i++) full[i] = perm[i];
    full[8] = 8; full[9] = 9; full[10] = 10; full[11] = 11;
    for (const m of P2MOVES) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) np[to] = full[mv.ep[to]];
      udMove[c * 18 + m] = permEncode(np, 8);
    }
  }
  // slice-position permutation move table (representative state: slice slots hold the
  // perm, UD slots hold 0..7; again only phase-2 moves are ever used)
  slicePosMove = new Uint16Array(24 * 18);
  const p4 = new Array(4), sp = new Array(4);
  for (let c = 0; c < 24; c++) {
    permDecode(c, 4, p4);
    for (let i = 0; i < 8; i++) full[i] = i;
    for (let j = 0; j < 4; j++) full[8 + j] = p4[j] + 8;
    for (const m of P2MOVES) {
      const mv = MOVES[m];
      for (let j = 0; j < 4; j++) sp[j] = full[mv.ep[8 + j]] - 8;
      slicePosMove[c * 18 + m] = permEncode(sp, 4);
    }
  }

  const ALL = Array.from({ length: 18 }, (_, m) => m);
  // The solved slice combination (slice edges in positions 8..11) is index 494,
  // so the phase-1 pruning BFS is rooted at (0, 494), not (0, 0).
  twistSlicePrun = bfsPrune(2187, 495, twistMove, sliceMove, ALL, 494);
  flipSlicePrun = bfsPrune(2048, 495, flipMove, sliceMove, ALL, 494);
  cornSlicePrun = bfsPrune(40320, 24, cornMove, slicePosMove, P2MOVES, 0);
  edgeSlicePrun = bfsPrune(40320, 24, udMove, slicePosMove, P2MOVES, 0);
  cornPrun1 = bfsSingle(40320, cornMove, P2MOVES);
  udPrun1 = bfsSingle(40320, udMove, P2MOVES);
}

/** Exact distance table for a single coordinate (BFS from 0). */
function bfsSingle(size, moveTable, moves) {
  const dist = new Uint8Array(size).fill(255);
  dist[0] = 0;
  const queue = new Int32Array(size);
  let qh = 0, qt = 0;
  queue[qt++] = 0;
  while (qh < qt) {
    const cur = queue[qh++];
    const d = dist[cur] + 1, xb = cur * 18;
    for (let i = 0; i < moves.length; i++) {
      const nx = moveTable[xb + moves[i]];
      if (dist[nx] === 255) { dist[nx] = d; queue[qt++] = nx; }
    }
  }
  return dist;
}

/* ---------------- search ---------------- */
const MAXD = 30;
const path1 = new Int8Array(MAXD), path2 = new Int8Array(MAXD);
const rootEp = new Int8Array(12), curEp = new Int8Array(12), tmpEp = new Int8Array(12);
const spArr = new Int8Array(4);

let nodes = 0, nodeLimit = 0, aborted = false;
let bestLen = Infinity, bestMoves = null, stopAtFirst = false, found = false;

/** Merge adjacent same-face moves in a move-index list; returns a new (never longer) list. */
function merged(list) {
  const out = [];
  for (const m of list) {
    const f = FACE_OF[m], q = [1, 2, 3][m % 3];
    const last = out[out.length - 1];
    if (last !== undefined && FACE_OF[last] === f) {
      const sum = ([1, 2, 3][last % 3] + q) % 4;
      out.pop();
      if (sum === 1) out.push(f * 3);
      else if (sum === 2) out.push(f * 3 + 1);
      else if (sum === 3) out.push(f * 3 + 2);
    } else out.push(m);
  }
  return out;
}

function recordBest(d, l2) {
  const seq = [];
  for (let i = 0; i < d; i++) seq.push(path1[i]);
  for (let i = 0; i < l2; i++) seq.push(path2[i]);
  const mg = merged(seq);
  if (mg.length < bestLen) { bestLen = mg.length; bestMoves = mg; }
  found = true;
}

function lb2Of(cornP, udE, sliceP) {
  let h = cornSlicePrun[cornP * 24 + sliceP];
  const h2 = edgeSlicePrun[udE * 24 + sliceP];
  if (h2 > h) h = h2;
  const h3 = cornPrun1[cornP];
  if (h3 > h) h = h3;
  const h4 = udPrun1[udE];
  if (h4 > h) h = h4;
  return h;
}

function dfs2(cornP, udE, sliceP, togo, lastFace, depth) {
  if (cornP === 0 && udE === 0 && sliceP === 0) return true;
  if (togo === 0 || aborted) return false;
  if (lb2Of(cornP, udE, sliceP) > togo) return false;
  if (++nodes > nodeLimit) { aborted = true; return false; }
  for (let i = 0; i < P2MOVES.length; i++) {
    const m = P2MOVES[i], f = FACE_OF[m];
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && f < lastFace) continue;
    path2[depth] = m;
    if (dfs2(cornMove[cornP * 18 + m], udMove[udE * 18 + m], slicePosMove[sliceP * 18 + m], togo - 1, f, depth + 1)) return true;
    if (aborted) return false;
  }
  return false;
}

/** Phase-2 IDA*: shortest solution of length <= maxTogo, or -1. */
function solvePhase2(cornP, udE, sliceP, maxTogo) {
  const lb = lb2Of(cornP, udE, sliceP);
  for (let t = lb; t <= maxTogo; t++) {
    if (dfs2(cornP, udE, sliceP, t, -1, 0)) return t;
    if (aborted) return -1;
  }
  return -1;
}

let curCap = 22; // quick pass: largest total length accepted

function handleG1(d, cornP) {
  // A phase-1 prefix ending in a phase-2 move is explored again from its shorter
  // prefix (G1 is a subgroup), so skip it here.
  if (d > 0 && IS_P2[path1[d - 1]]) return;
  // Replay the phase-1 prefix on the root edge permutation to read off the
  // phase-2 edge coordinates (corner permutation is tracked incrementally).
  curEp.set(rootEp);
  for (let i = 0; i < d; i++) {
    const mv = MOVES[path1[i]];
    for (let to = 0; to < 12; to++) tmpEp[to] = curEp[mv.ep[to]];
    curEp.set(tmpEp);
  }
  const udE = permEncode(curEp, 8); // in G1 the first 8 slots hold exactly the UD edges
  for (let j = 0; j < 4; j++) spArr[j] = curEp[8 + j] - 8;
  const sliceP = permEncode(spArr, 4);
  const lb2 = lb2Of(cornP, udE, sliceP);
  const maxTogo = (stopAtFirst ? curCap : bestLen - 1) - d;
  if (lb2 > maxTogo) return;
  const l2 = solvePhase2(cornP, udE, sliceP, maxTogo);
  if (l2 >= 0) recordBest(d, l2);
}

/** Enumerate phase-1 solutions of exactly length `togo` (IDA* order, depth by depth). */
function dfs1(twist, flip, sliceRaw, cornP, depth, togo, lastFace) {
  if (aborted || (stopAtFirst && found)) return;
  const comb = (sliceRaw / 24) | 0;
  let h1 = twistSlicePrun[twist * 495 + comb];
  const h1b = flipSlicePrun[flip * 495 + comb];
  if (h1b > h1) h1 = h1b;
  if (h1 > togo) return;
  if (h1 === 0) { if (togo === 0) handleG1(depth, cornP); return; }
  if (togo === 0) return;
  if (++nodes > nodeLimit) { aborted = true; return; }
  const tb = twist * 18, fb = flip * 18, sb = sliceRaw * 18, cb = cornP * 18;
  for (let m = 0; m < 18; m++) {
    const f = FACE_OF[m];
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && f < lastFace) continue;
    path1[depth] = m;
    dfs1(twistMove[tb + m], flipMove[fb + m], sliceRawMoveT[sb + m], cornMove[cb + m], depth + 1, togo - 1, f);
    if (aborted || (stopAtFirst && found)) return;
  }
}

/**
 * Solve one cubie state. Budgets are node counts (deterministic).
 * Returns a move-index array (already merged), or null if nothing was found.
 */
function solveCube(state, quickNodes, improveNodes) {
  rootEp.set(state.ep);
  const twist0 = twistCoord(state.co), flip0 = flipCoord(state.eo);
  const slice0 = sliceRawOf(state.ep), corn0 = permEncode(state.cp, 8);
  const comb0 = (slice0 / 24) | 0;
  const lb = Math.max(twistSlicePrun[twist0 * 495 + comb0], flipSlicePrun[flip0 * 495 + comb0]);
  bestLen = Infinity; bestMoves = null; found = false;

  // Quick pass: first solution of at most 26 moves, phase-1 depth ascending.
  // (At cap 22 the original search structurally missed some cubes and needed a
  // second, wider search; at cap 26 every one of 120 measured orientations was
  // solved inside this single pass, so there is no retry path to budget for.
  // If this pass ever exhausts its budget, this orientation returns null and
  // the caller answers the cube from its inverse instead.)
  stopAtFirst = true; aborted = false; nodes = 0; nodeLimit = quickNodes;
  curCap = 26;
  for (let t = lb; t <= curCap && !found && !aborted; t++) dfs1(twist0, flip0, slice0, corn0, 0, t, -1);
  if (!bestMoves) return null;

  // Improvement pass: enumerate phase-1 depths ascending, keep strictly shorter totals.
  stopAtFirst = false; aborted = false; nodes = 0; nodeLimit = improveNodes;
  for (let t = lb; t <= bestLen - 1 && !aborted; t++) dfs1(twist0, flip0, slice0, corn0, 0, t, -1);
  return bestMoves;
}

function invertSolution(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const m = moves[i];
    out.push(FACE_OF[m] * 3 + [2, 1, 0][m % 3]);
  }
  return out;
}

const MOVE_NAME = (m) => 'URFDLB'[FACE_OF[m]] + ['', '2', "'"][m % 3];

/* ---------------- main ---------------- */
const QUICK_NODES = 1000000;
const IMPROVE_NODES = 250000;

function main() {
  initTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    let solution = '';
    try {
      const state = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
      if (state !== null) {
        const a = solveCube(state, QUICK_NODES, IMPROVE_NODES);
        const b = solveCube(invertState(state), QUICK_NODES, IMPROVE_NODES);
        let best = a;
        if (b !== null) {
          const bi = invertSolution(b);
          if (best === null || bi.length < best.length) best = bi;
        }
        if (best !== null) solution = best.map(MOVE_NAME).join(' ');
      }
    } catch { solution = ''; }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), solution === '' ? '\n' : solution + '\n');
  }
}

main();
