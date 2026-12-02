// Nonogram solver: one program answers 10 instances.
// Reads /input/<id>/puzzle.txt (or MAKEFUN_INPUT_DIR), writes
// /output/<id>/solution.txt ('#' filled, '.' empty, one line per row).
// Deterministic: no clock, no randomness, no network. Work is budgeted by
// counted operations (line solves, probes, search nodes), never by time,
// so two executions write the same bytes.
//
// Method, written from scratch:
//  1. Exact line solving with prefix/suffix DP over each row/column clue:
//     a cell forced in every placement consistent with the clue and the
//     cells already known is fixed. Iterate rows+columns to a fixed point.
//  2. Line probing: for an unknown cell, test each value against its own
//     row and column alone; a value impossible in either line is ruled out.
//  3. Full probing: tentatively set an unknown cell, propagate the whole
//     grid; a contradiction fixes the cell to the other value. Only the
//     most-constrained cells are tried, under a probe cap.
//  4. Depth-first search on the most-constrained unknown cell, with
//     propagation after each guess, under a deterministic node budget.
//  5. Anything still unknown when the budget runs out is written '.' so
//     the answer stays well-formed (a wrong grid scores 0 for that
//     instance, but the entry still passes the format gate).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell states.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work counters (never the wall clock).
let lineSolves = 0;
let probes = 0;
let searchNodes = 0;
// Global cap: bound the whole set's work far inside the 60 s wall.
// Hitting it stops the expensive stages (probing/search) cleanly; it is
// never reported as a contradiction.
const GLOBAL_LINE_SOLVE_CAP = 600000;
const LINE_PROBE_CAP_PER_PUZZLE = 20000;
const FULL_PROBE_CAP_PER_PUZZLE = 600;
const SEARCH_NODE_CAP_BASE = 2000;
const SEARCH_NODE_CAP_PER_CELL = 3;

type Clue = number[];

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: Clue[];
  cols: Clue[];
}

// Scratch buffers reused by solveLine (single-threaded, deterministic).
// Lines are at most 70 cells, clues at most 35 blocks; stride 64 is ample.
const SCRATCH_STRIDE = 64;
const S_BUF = new Uint8Array(128 * SCRATCH_STRIDE);
const T_BUF = new Uint8Array(128 * SCRATCH_STRIDE);

// ---- exact line solver -------------------------------------------------
// known: Int8Array of length n (UNKNOWN/FILLED/EMPTY). clue: block lengths
// ([0] means the line must be all empty). Returns an Int8Array of forced
// states (UNKNOWN where the cell can go either way), or null when the line
// is inconsistent with the clue and the known cells.
function solveLine(known: Int8Array, clue: Clue): Int8Array | null {
  lineSolves++;
  const n = known.length;
  const canFill = new Uint8Array(n);
  const canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    canFill[i] = known[i] !== EMPTY ? 1 : 0;
    canEmpty[i] = known[i] !== FILLED ? 1 : 0;
  }
  const fillBad = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (canFill[i] ? 0 : 1);
  const allFill = (a: number, b: number): boolean => fillBad[b] - fillBad[a] === 0;

  if (clue.length === 1 && clue[0] === 0) {
    for (let i = 0; i < n; i++) if (known[i] === FILLED) return null;
    return new Int8Array(n).fill(EMPTY);
  }
  const k = clue.length;
  const stride = SCRATCH_STRIDE;
  const S = S_BUF;
  const T = T_BUF;
  const sIdx = (i: number, j: number): number => i * stride + j;
  const tIdx = (i: number, j: number): number => i * stride + j;
  // S[i][j]: first j blocks fit in the first i cells.
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) S[sIdx(i, j)] = 0;
  S[sIdx(0, 0)] = 1;
  for (let i = 1; i <= n; i++) S[sIdx(i, 0)] = S[sIdx(i - 1, 0)] && canEmpty[i - 1] === 1 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = canEmpty[i - 1] === 1 && S[sIdx(i - 1, j)] === 1;
      if (!ok && i >= b && allFill(i - b, i)) {
        if (i - b === 0) ok = j === 1;
        else ok = canEmpty[i - b - 1] === 1 && S[sIdx(i - b - 1, j - 1)] === 1;
      }
      S[sIdx(i, j)] = ok ? 1 : 0;
    }
  }
  if (S[sIdx(n, k)] !== 1) return null;
  // T[i][j]: blocks j..k-1 fit in cells i..n-1.
  for (let i = 0; i <= n; i++) for (let j = 0; j <= k; j++) T[tIdx(i, j)] = 0;
  T[tIdx(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) T[tIdx(i, k)] = canEmpty[i] === 1 && T[tIdx(i + 1, k)] === 1 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = canEmpty[i] === 1 && T[tIdx(i + 1, j)] === 1;
      if (!ok && i + b <= n && allFill(i, i + b)) {
        if (i + b === n) ok = j + 1 === k;
        else ok = canEmpty[i + b] === 1 && T[tIdx(i + b + 1, j + 1)] === 1;
      }
      T[tIdx(i, j)] = ok ? 1 : 0;
    }
  }
  const out = new Int8Array(n);
  for (let c = 0; c < n; c++) {
    let canBeEmpty = 0;
    if (canEmpty[c] === 1) {
      for (let j = 0; j <= k; j++) {
        if (S[sIdx(c, j)] === 1 && T[tIdx(c + 1, j)] === 1) { canBeEmpty = 1; break; }
      }
    }
    let canBeFilled = 0;
    for (let j = 0; j < k && canBeFilled === 0; j++) {
      const b = clue[j]!;
      const sMin = Math.max(0, c - b + 1);
      const sMax = Math.min(c, n - b);
      for (let s = sMin; s <= sMax; s++) {
        const prefixOk = s === 0 ? j === 0 : canEmpty[s - 1] === 1 && S[sIdx(s - 1, j)] === 1;
        if (!prefixOk) continue;
        const e = s + b;
        const suffixOk = e === n ? j + 1 === k : canEmpty[e] === 1 && T[tIdx(e + 1, j + 1)] === 1;
        if (!suffixOk) continue;
        if (allFill(s, e)) { canBeFilled = 1; break; }
      }
    }
    if (canBeFilled === 1 && canBeEmpty === 0) out[c] = FILLED;
    else if (canBeEmpty === 1 && canBeFilled === 0) out[c] = EMPTY;
    else if (canBeFilled === 0 && canBeEmpty === 0) return null;
    else out[c] = UNKNOWN;
  }
  return out;
}

// ---- puzzle state ------------------------------------------------------
class Grid {
  w: number;
  h: number;
  cells: Int8Array; // row-major, h*w
  constructor(w: number, h: number, cells?: Int8Array) {
    this.w = w;
    this.h = h;
    this.cells = cells ?? new Int8Array(w * h);
  }
  clone(): Grid {
    return new Grid(this.w, this.h, new Int8Array(this.cells));
  }
  at(r: number, c: number): number {
    return this.cells[r * this.w + c]!;
  }
  set(r: number, c: number, v: number): void {
    this.cells[r * this.w + c] = v;
  }
  unknowns(): number {
    let n = 0;
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === UNKNOWN) n++;
    return n;
  }
}

function workLeft(): boolean {
  return lineSolves <= GLOBAL_LINE_SOLVE_CAP;
}

// Propagate line solving to a fixed point. Mutates g. Returns false only
// on a genuine contradiction.
function propagate(g: Grid, p: Puzzle): boolean {
  const total = p.h + p.w;
  const dirty = new Uint8Array(total).fill(1);
  const stack: number[] = [];
  for (let i = total - 1; i >= 0; i--) stack.push(i);
  const line = new Int8Array(Math.max(p.w, p.h));
  while (stack.length > 0) {
    const id = stack.pop()!;
    if (dirty[id] === 0) continue;
    dirty[id] = 0;
    const isRow = id < p.h;
    const n = isRow ? p.w : p.h;
    const clue = isRow ? p.rows[id]! : p.cols[id - p.h]!;
    for (let i = 0; i < n; i++) {
      line[i] = isRow ? g.at(id, i) : g.at(i, id - p.h);
    }
    const forced = solveLine(line.subarray(0, n), clue);
    if (forced === null) return false;
    for (let i = 0; i < n; i++) {
      const v = forced[i]!;
      if (v === UNKNOWN) continue;
      if (isRow) {
        if (g.at(id, i) === UNKNOWN) {
          g.set(id, i, v);
          const colId = p.h + i;
          if (dirty[colId] === 0) { dirty[colId] = 1; stack.push(colId); }
        }
      } else {
        if (g.at(i, id - p.h) === UNKNOWN) {
          g.set(i, id - p.h, v);
          if (dirty[i] === 0) { dirty[i] = 1; stack.push(i); }
        }
      }
    }
  }
  return true;
}

// Pick the most-constrained unknown cell: the unknown cell of the line
// (row or column) with the fewest unknowns; ties break by lowest line id,
// then lowest cell index. Deterministic.
function pickCell(g: Grid, p: Puzzle): [number, number] | null {
  let bestLine = -1;
  let bestCount = Infinity;
  let bestIsRow = true;
  for (let r = 0; r < p.h; r++) {
    let u = 0;
    for (let c = 0; c < p.w; c++) if (g.at(r, c) === UNKNOWN) u++;
    if (u > 0 && u < bestCount) { bestCount = u; bestLine = r; bestIsRow = true; }
  }
  for (let c = 0; c < p.w; c++) {
    let u = 0;
    for (let r = 0; r < p.h; r++) if (g.at(r, c) === UNKNOWN) u++;
    if (u > 0 && u < bestCount) { bestCount = u; bestLine = c; bestIsRow = false; }
  }
  if (bestLine < 0) return null;
  if (bestIsRow) {
    for (let c = 0; c < p.w; c++) if (g.at(bestLine, c) === UNKNOWN) return [bestLine, c];
  } else {
    for (let r = 0; r < p.h; r++) if (g.at(r, bestLine) === UNKNOWN) return [r, bestLine];
  }
  return null;
}

// Line probing: test each value of an unknown cell against its own row and
// column alone (no grid copy). A value impossible in either line is ruled
// out. Repeats until a full pass fixes nothing or the cap is hit.
function lineProbe(g: Grid, p: Puzzle, cap: number): boolean {
  let used = 0;
  const rowKnown = new Int8Array(p.w);
  const colKnown = new Int8Array(p.h);
  for (;;) {
    let fixed = false;
    for (let r = 0; r < p.h; r++) {
      for (let c = 0; c < p.w; c++) {
        if (g.at(r, c) !== UNKNOWN) continue;
        if (used >= cap || !workLeft()) return true;
        for (let i = 0; i < p.w; i++) rowKnown[i] = g.at(r, i);
        for (let i = 0; i < p.h; i++) colKnown[i] = g.at(i, c);
        let filledOk = true;
        let emptyOk = true;
        // FILLED in the row?
        rowKnown[c] = FILLED;
        if (solveLine(rowKnown, p.rows[r]!) === null) filledOk = false;
        // FILLED in the column?
        if (filledOk) {
          colKnown[r] = FILLED;
          if (solveLine(colKnown, p.cols[c]!) === null) filledOk = false;
        }
        // EMPTY in the row?
        rowKnown[c] = EMPTY;
        if (solveLine(rowKnown, p.rows[r]!) === null) emptyOk = false;
        // EMPTY in the column?
        if (emptyOk) {
          colKnown[r] = EMPTY;
          if (solveLine(colKnown, p.cols[c]!) === null) emptyOk = false;
        }
        used++;
        if (!filledOk && !emptyOk) return false; // genuine contradiction
        if (!filledOk || !emptyOk) {
          g.set(r, c, filledOk ? FILLED : EMPTY);
          if (!propagate(g, p)) return false;
          fixed = true;
        }
      }
    }
    if (!fixed) return true;
    if (g.unknowns() === 0) return true;
  }
}

// Full probing: tentatively set an unknown cell, propagate the whole grid;
// a contradiction fixes the cell to the other value. Only the
// most-constrained cells are tried, under a probe cap.
function fullProbe(g: Grid, p: Puzzle, cap: number): boolean {
  let used = 0;
  for (;;) {
    let fixed = false;
    // Most-constrained unknown cells first (fewest unknowns in their row
    // plus column), up to 60 per pass, deterministic order.
    const cands: [number, number, number][] = [];
    for (let r = 0; r < p.h; r++) {
      for (let c = 0; c < p.w; c++) {
        if (g.at(r, c) !== UNKNOWN) continue;
        let u = 0;
        for (let i = 0; i < p.w; i++) if (g.at(r, i) === UNKNOWN) u++;
        for (let i = 0; i < p.h; i++) if (g.at(i, c) === UNKNOWN) u++;
        cands.push([u, r, c]);
      }
    }
    cands.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    for (const [, r, c] of cands.slice(0, 60)) {
      if (g.at(r, c) !== UNKNOWN) continue;
      if (used >= cap || !workLeft()) return true;
      const t1 = g.clone();
      t1.set(r, c, FILLED);
      probes++; used++;
      if (!propagate(t1, p)) {
        g.set(r, c, EMPTY);
        if (!propagate(g, p)) return false;
        fixed = true;
        continue;
      }
      const t2 = g.clone();
      t2.set(r, c, EMPTY);
      probes++; used++;
      if (!propagate(t2, p)) {
        g.set(r, c, FILLED);
        if (!propagate(g, p)) return false;
        fixed = true;
      }
    }
    if (!fixed) return true;
    if (g.unknowns() === 0) return true;
  }
}

// Depth-first search with propagation. Returns a solved grid or null.
function search(g: Grid, p: Puzzle, budget: { n: number }): Grid | null {
  const cell = pickCell(g, p);
  if (cell === null) return g;
  const [r, c] = cell;
  for (const v of [FILLED, EMPTY]) {
    if (budget.n <= 0 || !workLeft()) return null;
    budget.n--;
    searchNodes++;
    const t = g.clone();
    t.set(r, c, v);
    if (!propagate(t, p)) continue;
    if (t.unknowns() === 0) return t;
    const solved = search(t, p, budget);
    if (solved !== null) return solved;
    if (budget.n <= 0 || !workLeft()) return null;
  }
  return null;
}

function solvePuzzle(p: Puzzle): Grid {
  const g = new Grid(p.w, p.h);
  if (!propagate(g, p)) return g;
  if (g.unknowns() === 0) return g;
  if (!lineProbe(g, p, LINE_PROBE_CAP_PER_PUZZLE)) return g;
  if (g.unknowns() === 0) return g;
  if (!fullProbe(g, p, FULL_PROBE_CAP_PER_PUZZLE)) return g;
  if (g.unknowns() === 0) return g;
  const budget = {
    n: SEARCH_NODE_CAP_BASE + SEARCH_NODE_CAP_PER_CELL * p.w * p.h,
  };
  const solved = search(g, p, budget);
  if (solved !== null) return solved;
  return g; // budget out: best effort, unknowns written as '.'
}

function parsePuzzle(id: string): Puzzle {
  const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
  const raw = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [w, h] = raw[0]!.split(/\s+/).map(Number);
  const parseClue = (s: string): Clue => s.split(/\s+/).map(Number);
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let i = 0; i < h!; i++) rows.push(parseClue(raw[1 + i]!));
  for (let i = 0; i < w!; i++) cols.push(parseClue(raw[1 + h! + i]!));
  return { id, w: w!, h: h!, rows, cols };
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  const puzzles = ids.map(parsePuzzle);
  // Small puzzles first: cheap wins banked before the big ones.
  puzzles.sort((a, b) => a.w * a.h - b.w * b.h);
  for (const p of puzzles) {
    const g = solvePuzzle(p);
    const lines: string[] = [];
    for (let r = 0; r < p.h; r++) {
      let s = '';
      for (let c = 0; c < p.w; c++) {
        const v = g.at(r, c);
        s += v === FILLED ? '#' : '.';
      }
      lines.push(s);
    }
    mkdirSync(join(OUT_DIR, p.id), { recursive: true });
    writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
