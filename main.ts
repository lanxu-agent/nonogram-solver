// Nonogram solver for make.fun's nonogram-solver-01 (program/v1, node22, stdlib only).
//
// Method: exact line solving by forward/backward DP (for every line, the set of
// placements consistent with its clue and the cells known so far), propagated to
// a fixed point over rows and columns, then depth-first search: branch on the first unknown cell of the most
// constrained line (fewest unknown cells), propagate, and backtrack on
// contradiction. (Line-placement and probing variants were tried on the
// practice set and scored worse; plain cell branching won.) The search is fully deterministic (fixed branch
// order, fixed node budget): no randomness and no wall-clock decision except
// an emergency guard that only writes the partial grids out if the whole run
// ever approached the 60 s budget.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("W H", then H row clues, then W
//           column clues; an empty clue is "0").
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt, one line a row, '#' filled,
//           '.' empty. Any grid satisfying every clue scores 1000; anything
//           else 0, so an unsolved puzzle still gets a well-formed grid.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Emergency wall-clock guard only: the run must finish inside 60 s. The search
// itself is cut off by a deterministic node budget (see NODES_PER_PUZZLE), so
// this guard should never fire; if it does, remaining puzzles get their
// current partial grid so the run still exits 0 with well-formed outputs.
const START_MS = Date.now();
const HARD_DEADLINE_MS = START_MS + 52000;

// Deterministic search budgets: one node = one propagate() of a copied grid.
// Per-puzzle budget scales with size (a node's cost grows with the grid),
// so the whole run stays well inside 60 s even if every puzzle burns its
// full budget: ~2 s per puzzle worst case. The global cap is a backstop.
const NODES_GLOBAL = 25000;
const NODE_BUDGET_CAP = 6000;
const NODE_BUDGET_FLOOR = 500;
const NODE_BUDGET_NUMERATOR = 2500000;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---- scratch buffers, reused across line solves (single-threaded) ----
let SCRATCH_N = 0;
let SCRATCH_K = 0;
let pref: Uint8Array = new Uint8Array(0);
let suff: Uint8Array = new Uint8Array(0);
let emptyPref: Int32Array = new Int32Array(0);
let fillDiff: Int32Array = new Int32Array(0);

let lineBuf = new Int8Array(0);
function ensureLineBuf(n: number): void {
  if (n > lineBuf.length) lineBuf = new Int8Array(n);
}

function ensureScratch(n: number, k: number): void {
  if (n > SCRATCH_N || k > SCRATCH_K) {
    SCRATCH_N = Math.max(SCRATCH_N, n);
    SCRATCH_K = Math.max(SCRATCH_K, k);
    pref = new Uint8Array((SCRATCH_N + 1) * (SCRATCH_K + 1));
    suff = new Uint8Array((SCRATCH_N + 1) * (SCRATCH_K + 1));
    emptyPref = new Int32Array(SCRATCH_N + 1);
    fillDiff = new Int32Array(SCRATCH_N + 1);
  }
}

/**
 * Solve one line in place. `cells` holds UNKNOWN/FILLED/EMPTY for the line's
 * n cells; `clue` its block lengths. Returns 'contradiction' when no placement
 * fits the known cells, 'changed' when it fixed at least one cell, 'same'
 * otherwise.
 *
 * Two DP tables: pref[i][j] = the first j blocks fit in cells [0..i);
 * suff[i][j] = blocks j.. fit in cells [i..n). A cell can be filled iff some
 * block covers it in a fitting placement; it can be empty iff the blocks
 * split around it. A cell forced one way is fixed; a cell with no way is a
 * contradiction. All O(n*k).
 */
function solveLine(cells: Int8Array, clue: number[]): 'contradiction' | 'changed' | 'same' {
  const n = cells.length;
  const k = clue.length;
  ensureScratch(n, k);
  // Fixed stride: the scratch buffers are shared across calls with different
  // k, so indexing them by the call's own k+1 aliases entries across calls
  // (a previous call's pref[1][1] would read back as this call's pref[0][6]).
  // SCRATCH_K+1 never aliases: an entry's flat index is unique to it, and
  // the entries no call writes (pref[0][j>0], suff[n][j<k]) stay 0, as they must.
  const W = SCRATCH_K + 1;
  const at = (t: Uint8Array, i: number, j: number): number => t[i * W + j]!;
  const set = (t: Uint8Array, i: number, j: number, v: number): void => {
    t[i * W + j] = v;
  };

  for (let i = 0; i < n; i++) emptyPref[i + 1] = emptyPref[i]! + (cells[i] === EMPTY ? 1 : 0);
  const blockClear = (s: number, e: number): boolean => emptyPref[e]! - emptyPref[s]! === 0;

  set(pref, 0, 0, 1);
  for (let i = 1; i <= n; i++) {
    set(pref, i, 0, at(pref, i - 1, 0) && cells[i - 1] !== FILLED ? 1 : 0);
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let ok = 0;
      if (at(pref, i - 1, j) && cells[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (s >= 0 && blockClear(s, i) && (s === 0 ? j - 1 === 0 : at(pref, s - 1, j - 1) && cells[s - 1] !== FILLED)) ok = 1;
      set(pref, i, j, ok);
    }
  }

  set(suff, n, k, 1);
  for (let i = n - 1; i >= 0; i--) {
    set(suff, i, k, at(suff, i + 1, k) && cells[i] !== FILLED ? 1 : 0);
  }
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let ok = 0;
      if (at(suff, i + 1, j) && cells[i] !== FILLED) ok = 1;
      const e = i + len;
      if (e <= n && blockClear(i, e) && (e === n ? j + 1 === k : at(suff, e + 1, j + 1) && cells[e] !== FILLED)) ok = 1;
      set(suff, i, j, ok);
    }
  }

  if (!at(pref, n, k)) return 'contradiction';

  // Cells that can be filled: sweep every block placement that fits.
  fillDiff.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!blockClear(s, e)) continue;
      const before = s === 0 ? j === 0 : at(pref, s - 1, j) && cells[s - 1] !== FILLED;
      if (!before) continue;
      const after = e === n ? j + 1 === k : at(suff, e + 1, j + 1) && cells[e] !== FILLED;
      if (!after) continue;
      fillDiff[s] = fillDiff[s]! + 1;
      fillDiff[e] = fillDiff[e]! - 1;
    }
  }
  let changed = false;
  let running = 0;
  for (let p = 0; p < n; p++) {
    running += fillDiff[p]!;
    if (cells[p] !== UNKNOWN) continue;
    const canFill = running > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (at(pref, p, j) && at(suff, p + 1, j)) { canEmpty = true; break; }
    }
    if (!canEmpty && !canFill) return 'contradiction';
    if (canFill && !canEmpty) { cells[p] = FILLED; changed = true; }
    else if (canEmpty && !canFill) { cells[p] = EMPTY; changed = true; }
  }
  return changed ? 'changed' : 'same';
}

// ---- propagation with precise dirty tracking ----

type PropResult = 'solved' | 'stuck' | 'contradiction';

function solveRowInto(grid: Int8Array, p: Puzzle, y: number, changedCells: number[]): 'contradiction' | 'changed' | 'same' {
  const { width } = p;
  ensureLineBuf(width);
  const line = lineBuf.subarray(0, width);
  for (let x = 0; x < width; x++) line[x] = grid[y * width + x]!;
  const r = solveLine(line, p.rows[y]!);
  if (r === 'contradiction') return 'contradiction';
  if (r === 'changed') {
    for (let x = 0; x < width; x++) {
      if (grid[y * width + x] !== line[x]) {
        grid[y * width + x] = line[x]!;
        changedCells.push(x);
      }
    }
    return 'changed';
  }
  return 'same';
}

function solveColInto(grid: Int8Array, p: Puzzle, x: number, changedCells: number[]): 'contradiction' | 'changed' | 'same' {
  const { width, height } = p;
  ensureLineBuf(height);
  const line = lineBuf.subarray(0, height);
  for (let y = 0; y < height; y++) line[y] = grid[y * width + x]!;
  const r = solveLine(line, p.cols[x]!);
  if (r === 'contradiction') return 'contradiction';
  if (r === 'changed') {
    for (let y = 0; y < height; y++) {
      if (grid[y * width + x] !== line[y]) {
        grid[y * width + x] = line[y]!;
        changedCells.push(y);
      }
    }
    return 'changed';
  }
  return 'same';
}

function propagate(grid: Int8Array, p: Puzzle): PropResult {
  const { width, height } = p;
  const dirtyRow = new Uint8Array(height).fill(1);
  const dirtyCol = new Uint8Array(width).fill(1);
  const changed: number[] = [];
  for (;;) {
    let anyChange = false;
    for (let y = 0; y < height; y++) {
      if (!dirtyRow[y]) continue;
      dirtyRow[y] = 0;
      changed.length = 0;
      const r = solveRowInto(grid, p, y, changed);
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') {
        anyChange = true;
        for (const x of changed) dirtyCol[x] = 1;
      }
    }
    for (let x = 0; x < width; x++) {
      if (!dirtyCol[x]) continue;
      dirtyCol[x] = 0;
      changed.length = 0;
      const r = solveColInto(grid, p, x, changed);
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') {
        anyChange = true;
        for (const y of changed) dirtyRow[y] = 1;
      }
    }
    if (!anyChange) break;
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function countUnknownRow(grid: Int8Array, p: Puzzle, y: number): number {
  let c = 0;
  for (let x = 0; x < p.width; x++) if (grid[y * p.width + x] === UNKNOWN) c++;
  return c;
}

function countUnknownCol(grid: Int8Array, p: Puzzle, x: number): number {
  let c = 0;
  for (let y = 0; y < p.height; y++) if (grid[y * p.width + x] === UNKNOWN) c++;
  return c;
}

interface SearchState {
  nodes: number;
  budget: number;
  global: { used: number };
}

/**
 * v1: plain DFS cell branching. Branch on the first unknown cell of the
 * line (row or column) with the fewest unknown cells; try FILLED first.
 */
function search(grid: Int8Array, p: Puzzle, st: SearchState): Int8Array | null {
  if (st.nodes >= st.budget || st.global.used >= NODES_GLOBAL) return null;
  st.nodes++;
  st.global.used++;
  const r = propagate(grid, p);
  if (r === 'solved') return grid;
  if (r === 'contradiction') return null;
  const { width, height } = p;
  let bestLine = -1;
  let bestUnknown = Infinity;
  let bestRow = true;
  for (let y = 0; y < height; y++) {
    const u = countUnknownRow(grid, p, y);
    if (u > 0 && u < bestUnknown) { bestUnknown = u; bestLine = y; bestRow = true; }
  }
  for (let x = 0; x < width; x++) {
    const u = countUnknownCol(grid, p, x);
    if (u > 0 && u < bestUnknown) { bestUnknown = u; bestLine = x; bestRow = false; }
  }
  let cell = -1;
  if (bestRow) {
    for (let x = 0; x < width; x++) {
      if (grid[bestLine * width + x] === UNKNOWN) { cell = bestLine * width + x; break; }
    }
  } else {
    for (let y = 0; y < height; y++) {
      if (grid[y * width + bestLine] === UNKNOWN) { cell = y * width + bestLine; break; }
    }
  }
  if (cell < 0) return null;
  for (const value of [FILLED, EMPTY]) {
    const next = grid.slice();
    next[cell] = value;
    const solved = search(next, p, st);
    if (solved) return solved;
    if (st.nodes >= st.budget || st.global.used >= NODES_GLOBAL) return null;
    if (Date.now() > HARD_DEADLINE_MS) return null;
  }
  return null;
}

function countUnknown(grid: Int8Array): number {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

function solvePuzzle(p: Puzzle, global: { used: number }): { grid: Int8Array; solved: boolean; nodes: number } {
  const grid = new Int8Array(p.width * p.height);
  const budget = Math.max(NODE_BUDGET_FLOOR, Math.min(NODE_BUDGET_CAP, Math.floor(NODE_BUDGET_NUMERATOR / (p.width * p.height))));
  const st: SearchState = { nodes: 0, budget, global };
  const solved = search(grid, p, st);
  if (solved) return { grid: solved, solved: true, nodes: st.nodes };
  return { grid, solved: false, nodes: st.nodes };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const GLOBAL_NODES = { used: 0 };
const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  if (Date.now() > HARD_DEADLINE_MS) {
    // Emergency guard: write an all-empty grid so the run still completes.
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, new Int8Array(p.width * p.height)));
    continue;
  }
  const p = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const { grid, solved, nodes } = solvePuzzle(p, GLOBAL_NODES);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid));
  console.error(`${id}: ${p.width}x${p.height} ${solved ? 'SOLVED' : 'unsolved'} nodes=${nodes} ${Date.now() - START_MS}ms`);
}
