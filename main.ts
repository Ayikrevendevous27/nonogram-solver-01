// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation, probing, and depth-first search with probability-guided
// branching. One run answers a whole set of 10 puzzles, deterministically:
// no clock, no randomness, every choice fixed by the puzzle itself.
//
// A cell is 0 unknown, 1 filled, 2 empty. puzzle.txt is "<width> <height>",
// then one line of block lengths per row, top to bottom, then one per
// column, left to right; an empty line's clue is "0". solution.txt is one
// line per row of '#' and '.', a newline after each line.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0;
const F = 1;
const E = 2;
const CAP = 1000000000; // placement counts are capped here; only ratios matter

// ---------------------------------------------------------------------------
// Exact line solving.
//
// solveLine(line, clue, out) writes into out, for every cell, the value
// every placement of the blocks consistent with the known cells agrees on
// (U where placements disagree), and answers false when no placement fits.
// It runs two passes over the line: fwd[j][i] says whether the first j
// blocks fit inside the first i cells, bwd[j][i] whether blocks j..k-1 fit
// inside cells i..L-1. A cell can be empty when some split of the blocks
// leaves it out, and can be filled when some block can start so that it
// covers the cell with both sides feasible.
//
// lineCounts(line, clue, fillWays) additionally counts, capped at CAP, how
// many placements fill each cell, and answers the total placement count
// (0 when none fits). The ratio fillWays[c] / total is the share of
// placements that fill cell c, used to pick branch cells and value order.
// ---------------------------------------------------------------------------

// Scratch space, reused across calls so the hot loop allocates nothing.
// Plain arrays: measurably faster than typed arrays in these DP loops.
let fwd = [];
let bwd = [];
let fwdC = [];
let bwdC = [];
let fw = 0; // current fwd stride (L + 1)
let bw = 0; // current bwd stride (L + 2)
let emptyBefore = new Int32Array(0);
let filledBefore = new Int32Array(0);
let canEmpty = new Uint8Array(0);
let canFill = new Uint8Array(0);
let fillDiff = new Int32Array(0);
let fillDiffWays = new Float64Array(0);
let rowBuf = new Int8Array(0);
let rowOut = new Int8Array(0);
let colBuf = new Int8Array(0);
let colOut = new Int8Array(0);
let branchLine = new Int8Array(0);
let branchWays = new Float64Array(0);

function ensureScratch(L, k) {
  if (fwd.length < (k + 1) * (L + 1)) {
    fwd = new Array((k + 1) * (L + 1)).fill(0);
    fwdC = new Array((k + 1) * (L + 1)).fill(0);
  }
  if (bwd.length < (k + 1) * (L + 2)) {
    bwd = new Array((k + 1) * (L + 2)).fill(0);
    bwdC = new Array((k + 1) * (L + 2)).fill(0);
  }
  if (emptyBefore.length < L + 1) {
    emptyBefore = new Int32Array(L + 1);
    filledBefore = new Int32Array(L + 1);
    canEmpty = new Uint8Array(L);
    canFill = new Uint8Array(L);
    fillDiff = new Int32Array(L + 1);
    fillDiffWays = new Float64Array(L + 1);
  }
  fw = L + 1;
  bw = L + 2;
}

function ensureLineScratch(W, H) {
  if (rowBuf.length < W) {
    rowBuf = new Int8Array(W);
    rowOut = new Int8Array(W);
  }
  if (colBuf.length < H) {
    colBuf = new Int8Array(H);
    colOut = new Int8Array(H);
  }
  if (branchLine.length < Math.max(W, H)) {
    branchLine = new Int8Array(Math.max(W, H));
    branchWays = new Float64Array(Math.max(W, H));
  }
}

// Prefix counts of EMPTY and FILLED cells, shared by both passes.
function prefixCounts(line, L) {
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
  }
}

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line, L);

  // fwd[j * fw + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  // Boundary cells the loops below read but never write: j >= 1 blocks
  // cannot fit in an empty prefix, so they are 0 (the scratch buffers are
  // reused across calls, so they must be set, not left over).
  for (let j = 1; j <= k; j++) fwd[j * fw] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * fw;
    const prev = (j - 1) * fw;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== F;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          ok = j === 1
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== F && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * fw + L] !== 1) return false;

  // bwd[j * bw + i]: blocks j..k-1 fit in [i, L).
  const kl = k * bw;
  for (let i = 0; i <= L; i++) bwd[kl + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  // Same boundary rule: blocks j..k-1 (j < k) cannot fit in an empty suffix.
  for (let j = 0; j < k; j++) bwd[j * bw + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * bw;
    const next = (j + 1) * bw;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== F && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
          ok = j === k - 1
            ? bwd[kl + e] === 1
            : e < L && line[e] !== F && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some j blocks fit before it and the rest after.
  for (let c = 0; c < L; c++) {
    if (line[c] === F) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * fw + c] === 1 && bwd[j * bw + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  // A cell can be filled when some block can start so it covers the cell.
  // Mark coverage with a difference array (one add per valid start, not
  // one per covered cell), then scan it once.
  for (let c = 0; c <= L; c++) fillDiff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== F && fwd[j * fw + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[kl + e] === 1
        : e < L && line[e] !== F && bwd[(j + 1) * bw + e + 1] === 1;
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    canFill[c] = run > 0 ? 1 : 0;
    const f = canFill[c] === 1;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? U : f ? F : E;
  }
  return true;
}

// Counts placements (capped at CAP) and, per cell, how many of them fill
// it. Answers the total placement count, 0 when none fits. Uses the same
// two passes as solveLine, with sums instead of booleans.
function lineCounts(line, clue, fillWays) {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  prefixCounts(line, L);
  const cap = (v) => (v > CAP ? CAP : v);

  for (let i = 0; i <= L; i++) fwdC[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) fwdC[j * fw] = 0; // boundary: see solveLine
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * fw;
    const prev = (j - 1) * fw;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (line[i - 1] !== F) n += fwdC[base + i - 1];
      const s = i - len;
      if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
        if (j === 1) n += fwdC[s];
        else if (s >= 1 && line[s - 1] !== F) n += fwdC[prev + s - 1];
      }
      fwdC[base + i] = cap(n);
    }
  }
  const total = fwdC[k * fw + L];
  if (total === 0) return 0;

  const kl = k * bw;
  for (let i = 0; i <= L; i++) bwdC[kl + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = 0; j < k; j++) bwdC[j * bw + L] = 0; // boundary: see solveLine
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * bw;
    const next = (j + 1) * bw;
    for (let i = L - 1; i >= 0; i--) {
      let n = 0;
      if (line[i] !== F) n += bwdC[base + i + 1];
      const e = i + len;
      if (e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) n += bwdC[kl + e];
        else if (e < L && line[e] !== F) n += bwdC[next + e + 1];
      }
      bwdC[base + i] = cap(n);
    }
  }
  for (let c = 0; c <= L; c++) fillDiffWays[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
      let left = 0;
      if (j === 0) left = fwdC[s];
      else if (s >= 1 && line[s - 1] !== F) left = fwdC[j * fw + s - 1];
      if (left === 0) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwdC[kl + e];
      else if (e < L && line[e] !== F) right = bwdC[(j + 1) * bw + e + 1];
      if (right === 0) continue;
      const ways = cap(left * right);
      fillDiffWays[s] += ways;
      fillDiffWays[e] -= ways;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiffWays[c];
    // Cap only the finished per-cell value: capping the running sum would
    // lose counts that outlive an interval's end.
    fillWays[c] = run > CAP ? CAP : run;
  }
  return total;
}

// ---------------------------------------------------------------------------
// Propagation: line solving to a fixed point.
//
// propagate(p, grid, rowDirty, colDirty, budget) re-solves dirty lines
// until no line changes, or the work budget (counted in line solves) runs
// out. Answers 'solved' when no cell is unknown and every line still fits
// (a full line is skipped by the loop, so the final check re-solves each
// full line once), 'contradiction' when a line has no placement, 'stuck'
// when it settles with unknowns left, and 'budget' when the budget ends it.
// ---------------------------------------------------------------------------

function propagate(p, grid, rowDirty, colDirty, budget, work) {
  const W = p.width;
  const H = p.height;
  ensureLineScratch(W, H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === U) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'budget';
      // The shared buffers are sized to the largest puzzle seen so far;
      // the line solver reads line.length, so pass an exact-length view.
      if (!solveLine(rowBuf.subarray(0, W), p.rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === U) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.n > budget) return 'budget';
      if (!solveLine(colBuf.subarray(0, H), p.cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
  // No unknowns left: every line must still fit (full lines were skipped).
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (++work.n > budget) return 'budget';
    if (!solveLine(rowBuf.subarray(0, W), p.rows[y], rowOut)) return 'contradiction';
  }
  return 'solved';
}

function freshDirty(p) {
  return {
    rows: new Uint8Array(p.height).fill(1),
    cols: new Uint8Array(p.width).fill(1),
  };
}

// ---------------------------------------------------------------------------
// Probing: for each unknown cell, try it filled and empty with propagation
// seeded on that cell's row and column only. A value that contradicts is
// ruled out (the other is set, with the trial's deductions kept); cells
// both trials agree on are set too. Repeats until a full pass moves
// nothing. Answers the same statuses as propagate; 'budget' when the work
// budget runs out mid-pass.
// ---------------------------------------------------------------------------

function probe(p, grid, budget, work, probeCap) {
  const W = p.width;
  const H = p.height;
  // The caller just propagated to a fixed point, so the grid is already
  // settled; probing trials each seed only their cell's row and column.
  // This mirrors the kit's probe: a full pass over every unknown cell,
  // both values tried; a value that contradicts is ruled out and the
  // other trial's whole propagated grid is kept; cells both trials agree
  // on are set and the grid is re-propagated at once, so every trial in
  // the pass sees a grid at a fixed point. That re-propagation is what
  // makes the settlements accumulate instead of stalling.
  const trialF = new Int8Array(grid.length);
  const trialE = new Int8Array(grid.length);
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== U) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      trialF.set(grid);
      trialF[cell] = F;
      dr.fill(0);
      dc.fill(0);
      dr[y] = 1;
      dc[x] = 1;
      const a = propagate(p, trialF, dr, dc, budget, work);
      if (work.n > probeCap) return 'stuck';
      if (work.n > budget) return 'budget';
      if (a === 'solved') {
        grid.set(trialF);
        return 'solved';
      }
      trialE.set(grid);
      trialE[cell] = E;
      dr.fill(0);
      dc.fill(0);
      dr[y] = 1;
      dc[x] = 1;
      const b = propagate(p, trialE, dr, dc, budget, work);
      if (work.n > probeCap) return 'stuck';
      if (work.n > budget) return 'budget';
      if (b === 'solved' && a === 'contradiction') {
        grid.set(trialE);
        return 'solved';
      }
      if (a === 'contradiction' && b === 'contradiction') return 'contradiction';
      let changed = false;
      if (a === 'contradiction') {
        grid.set(trialE);
        changed = true;
      } else if (b === 'contradiction') {
        grid.set(trialF);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && trialF[i] !== U && trialF[i] === trialE[i]) {
            grid[i] = trialF[i];
            changed = true;
          }
        }
        if (changed) {
          const dd = freshDirty(p);
          const r = propagate(p, grid, dd.rows, dd.cols, budget, work);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch choice (cells): the line with the fewest unknown cells, and
// inside it the unknown cell whose fill share is closest to a half. The
// more likely value goes first.
function pickBranch(p, grid) {
  const W = p.width;
  const H = p.height;
  let bestLine = -1;
  let bestIsRow = true;
  let bestUnknown = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === U) n++;
    if (n > 0 && n < bestUnknown) { bestUnknown = n; bestLine = y; bestIsRow = true; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === U) n++;
    if (n > 0 && n < bestUnknown) { bestUnknown = n; bestLine = x; bestIsRow = false; }
  }
  if (bestLine < 0) return [-1, F];
  const L = bestIsRow ? W : H;
  ensureLineScratch(W, H);
  const line = branchLine;
  if (bestIsRow) { for (let x = 0; x < W; x++) line[x] = grid[bestLine * W + x]; }
  else { for (let y = 0; y < H; y++) line[y] = grid[y * W + bestLine]; }
  const clue = bestIsRow ? p.rows[bestLine] : p.cols[bestLine];
  const total = lineCounts(line.subarray(0, L), clue, branchWays);
  if (total === 0) return [-2, F];
  let bestCell = -1, bestGap = Infinity, bestProb = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== U) continue;
    const prob = branchWays[c] / total;
    const gap = Math.abs(prob - 0.5);
    if (gap < bestGap) { bestGap = gap; bestCell = c; bestProb = prob; }
  }
  const cell = bestIsRow ? bestLine * W + bestCell : bestCell * W + bestLine;
  return [cell, bestProb >= 0.5 ? F : E];
}

// ---------------------------------------------------------------------------
// Search: depth-first search over propagate (+ full probe at the root) and
// cell branches. Answers 'solved' (grid holds a solution), 'contradiction'
// (no solution under this grid), or 'budget' (the work budget ran out; the
// caller still writes a grid in the stated format, unknowns as empty).
// ---------------------------------------------------------------------------

function dfs(p, grid, budget, work, dr, dc, depth) {
  const W = p.width;
  const H = p.height;
  const status = propagate(p, grid, dr, dc, budget, work);
  if (status === 'budget') return 'budget';
  if (status === 'solved') return 'solved';
  if (status === 'contradiction') return 'contradiction';
  if (depth === 0) {
    // Full root probe, uncapped: on the 40-50 puzzles it settles almost
    // everything (kit probe: i005 1874->26, i006 1851->25 unknowns), so
    // the search below is then tiny. On the 60-70 puzzles it settles
    // almost nothing and costs one pass; the search still gets the rest
    // of the budget.
    const ps = probe(p, grid, budget, work, budget);
    if (ps === 'budget') return 'budget';
    if (ps === 'solved') return 'solved';
    if (ps === 'contradiction') return 'contradiction';
  }
  const [cell, first] = pickBranch(p, grid);
  if (cell < 0) return 'contradiction';
  for (const v of [first, first === F ? E : F]) {
    const g = grid.slice();
    g[cell] = v;
    const dr2 = new Uint8Array(H);
    const dc2 = new Uint8Array(W);
    dr2[(cell / W) | 0] = 1;
    dc2[cell % W] = 1;
    const s = dfs(p, g, budget, work, dr2, dc2, depth + 1);
    if (s === 'solved') {
      grid.set(g);
      return 'solved';
    }
    if (s === 'budget') return 'budget';
  }
  return 'contradiction';
}

function search(p, grid, budget, work) {
  const dr = new Uint8Array(p.height).fill(1);
  const dc = new Uint8Array(p.width).fill(1);
  return dfs(p, grid, budget, work, dr, dc, 0);
}

// ---------------------------------------------------------------------------
// Driver: one puzzle per /input/<id>/puzzle.txt, one solution per
// /output/<id>/solution.txt. A puzzle that runs out of work is answered
// with its partial grid (unknowns as '.'), still in the stated format.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function solveOne(p) {
  const grid = new Int8Array(p.width * p.height);
  const work = { n: 0 };
  // Work budget, not the clock (determinism). The 60-70 tier resists
  // propagation, probing, and search alike, so it gets a small budget
  // and fails fast; the wall is spent where the solver actually wins.
  // The smaller tiers get the formula, capped so the whole set stays
  // well inside the 60 s wall even on a slower container.
  const area = p.width * p.height;
  const budget = area > 2500 ? 50000 : Math.min(60000 + 100 * area, 150000);
  const status = search(p, grid, budget, work);
  return { grid, status, work: work.n };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solveOne(p);
    const out = [];
    for (let y = 0; y < p.height; y++) {
      let row = '';
      for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === F ? '#' : '.';
      out.push(row);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
