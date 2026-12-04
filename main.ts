// Nonogram solver: exact line solving by dynamic programming, constraint
// propagation, probing, and depth-first search with probability-guided
// branching, plus two-message belief propagation over line placements with
// decimation for the large puzzles. One run answers a whole set of 10
// puzzles, deterministically: no clock, no randomness, every choice fixed
// by the puzzle itself. Work is budgeted in line solves, never by time.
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
// Weighted line marginals (belief propagation messages).
//
// lineMarginals(line, clue, q, out) is lineCounts with per-cell weights:
// q[c] is the cavity belief that cell c is filled, from the perpendicular
// lines only, already clamped to [1e-3, 1-1e-3]. A placement's weight is
// the product over its cells of q[c] where it fills and 1-q[c] where it
// leaves empty, so out[c] is P(cell c filled | clue and q). The total
// weight is at most 1 (the weights of one cell sum to 1), and at least
// 1e-210 with the clamp, so plain float64 arithmetic neither overflows
// nor underflows; a total under 1e-290 means the beliefs contradict the
// line, and out is left at 0.5 (no information). Returns the total weight,
// 0 when no placement fits or the weights underflow.
//
// The same two passes as lineCounts, with sums replaced by weighted sums:
// the empty transition multiplies by wE, a block multiplies by the
// product of wF over its cells (prefix products with a zero count, so a
// known-empty cell inside a block gives exactly 0), and a separator cell
// between blocks multiplies by wE. Known cells take their weight from the
// line itself (filled: wF 1, wE 0; empty: the reverse), so q is only read
// for unknown cells.
// ---------------------------------------------------------------------------

let fwdW = [];
let bwdW = [];
let prefF = new Float64Array(0);
let zeroF = new Int32Array(0);
let wF = new Float64Array(0);
let wE = new Float64Array(0);
let margDiff = new Float64Array(0);
let blkProd = new Float64Array(0);

function ensureMargScratch(L, k) {
  if (fwdW.length < (k + 1) * (L + 1)) fwdW = new Array((k + 1) * (L + 1)).fill(0);
  if (bwdW.length < (k + 1) * (L + 2)) bwdW = new Array((k + 1) * (L + 2)).fill(0);
  if (prefF.length < L + 1) {
    prefF = new Float64Array(L + 1);
    zeroF = new Int32Array(L + 1);
    wF = new Float64Array(L);
    wE = new Float64Array(L);
    margDiff = new Float64Array(L + 1);
  }
  if (blkProd.length < k * L) blkProd = new Float64Array(k * L);
  fw = L + 1;
  bw = L + 2;
}

function lineMarginals(line, clue, q, out) {
  const L = line.length;
  const k = clue.length;
  ensureMargScratch(L, k);
  for (let c = 0; c < L; c++) {
    if (line[c] === F) { wF[c] = 1; wE[c] = 0; }
    else if (line[c] === E) { wF[c] = 0; wE[c] = 1; }
    else { wF[c] = q[c]; wE[c] = 1 - q[c]; }
  }
  prefF[0] = 1;
  zeroF[0] = 0;
  for (let c = 0; c < L; c++) {
    zeroF[c + 1] = zeroF[c] + (wF[c] === 0 ? 1 : 0);
    prefF[c + 1] = prefF[c] * (wF[c] === 0 ? 1 : wF[c]);
  }
  // blkProd[j * L + s]: product of wF over block j placed at [s, s+len),
  // 0 when a known-empty cell lies inside. One table serves all three
  // passes below, so the division happens once per (block, start).
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const base = j * L;
    for (let s = 0; s + len <= L; s++) {
      const e = s + len;
      blkProd[base + s] = zeroF[e] - zeroF[s] > 0 ? 0 : prefF[e] / prefF[s];
    }
  }

  // fwdW[j * fw + i]: weight of placements of blocks 0..j-1 in [0, i).
  fwdW[0] = 1;
  for (let i = 1; i <= L; i++) fwdW[i] = fwdW[i - 1] * wE[i - 1];
  for (let j = 1; j <= k; j++) {
    fwdW[j * fw] = 0;
    const len = clue[j - 1];
    const base = j * fw;
    const prev = (j - 1) * fw;
    const bpBase = (j - 1) * L;
    for (let i = 1; i <= L; i++) {
      let n = fwdW[base + i - 1] * wE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bp = blkProd[bpBase + s];
        if (bp > 0) {
          if (j === 1) n += fwdW[s] * bp;
          else if (s >= 1) n += fwdW[prev + s - 1] * wE[s - 1] * bp;
        }
      }
      fwdW[base + i] = n;
    }
  }
  const total = fwdW[k * fw + L];
  if (!(total > 1e-290)) {
    for (let c = 0; c < L; c++) out[c] = 0.5;
    return 0;
  }

  // bwdW[j * bw + i]: weight of placements of blocks j..k-1 in [i, L).
  const kl = k * bw;
  bwdW[kl + L] = 1;
  for (let i = L - 1; i >= 0; i--) bwdW[kl + i] = bwdW[kl + i + 1] * wE[i];
  for (let j = 0; j < k; j++) bwdW[j * bw + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * bw;
    const next = (j + 1) * bw;
    const bpBase = j * L;
    for (let i = L - 1; i >= 0; i--) {
      let n = bwdW[base + i + 1] * wE[i];
      const e = i + len;
      if (e <= L) {
        const bp = blkProd[bpBase + i];
        if (bp > 0) {
          if (j === k - 1) n += bp * bwdW[kl + e];
          else if (e < L) n += bp * wE[e] * bwdW[next + e + 1];
        }
      }
      bwdW[base + i] = n;
    }
  }
  for (let c = 0; c <= L; c++) margDiff[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const bpBase = j * L;
    for (let s = 0; s + len <= L; s++) {
      const bp = blkProd[bpBase + s];
      if (bp === 0) continue;
      let left = 0;
      if (j === 0) left = fwdW[s];
      else if (s >= 1) left = fwdW[j * fw + s - 1] * wE[s - 1];
      if (left === 0) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwdW[kl + e];
      else if (e < L) right = bwdW[(j + 1) * bw + e + 1] * wE[e];
      if (right === 0) continue;
      const ways = left * right * bp;
      margDiff[s] += ways;
      margDiff[e] -= ways;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += margDiff[c];
    let m = run / total;
    if (m < 0) m = 0;
    else if (m > 1) m = 1;
    out[c] = m;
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
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      // Full lines are solved too, not skipped: a line that became full
      // by a branch or decimation fix is never re-verified otherwise, and
      // a column-inconsistent value in its last cell would slip through
      // to a false 'solved'. Solving a consistent full line writes back
      // exactly what is there, so it changes nothing.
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
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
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
  // No unknowns left: every line must still fit; re-solve each line once
  // as a final check (a line whose last cell was set by a branch is
  // verified here even if no pass dirtied it afterwards).
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (++work.n > budget) return 'budget';
    if (!solveLine(rowBuf.subarray(0, W), p.rows[y], rowOut)) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    if (++work.n > budget) return 'budget';
    if (!solveLine(colBuf.subarray(0, H), p.cols[x], colOut)) return 'contradiction';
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
// more likely value goes first. When a BP run has filled the belief
// array, the share comes from the (global) BP beliefs instead of the
// line-local counts; otherwise it comes from lineCounts as before.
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
  if (bpAvailable) {
    let bestCell = -1, bestGap = Infinity, bestProb = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] !== U) continue;
      const prob = bpBel[bestIsRow ? bestLine * W + c : c * W + bestLine];
      const gap = Math.abs(prob - 0.5);
      if (gap < bestGap) { bestGap = gap; bestCell = c; bestProb = prob; }
    }
    if (bestCell >= 0) {
      const cell = bestIsRow ? bestLine * W + bestCell : bestCell * W + bestLine;
      return [cell, bestProb >= 0.5 ? F : E];
    }
  }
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

function dfs(p, grid, budget, work, dr, dc, depth, probeRoot) {
  const W = p.width;
  const H = p.height;
  const status = propagate(p, grid, dr, dc, budget, work);
  if (status === 'budget') return 'budget';
  if (status === 'solved') return 'solved';
  if (status === 'contradiction') return 'contradiction';
  if (depth === 0 && probeRoot) {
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
    const s = dfs(p, g, budget, work, dr2, dc2, depth + 1, probeRoot);
    if (s === 'solved') {
      grid.set(g);
      return 'solved';
    }
    if (s === 'budget') return 'budget';
  }
  return 'contradiction';
}

function search(p, grid, budget, work, probeRoot = true) {
  const dr = new Uint8Array(p.height).fill(1);
  const dc = new Uint8Array(p.width).fill(1);
  return dfs(p, grid, budget, work, dr, dc, 0, probeRoot);
}

// ---------------------------------------------------------------------------
// Belief propagation + decimation (the large-puzzle path).
//
// The factor graph has one factor per row and one per column; a factor's
// message to a cell is the line's marginal for that cell given the cavity
// beliefs from the perpendicular lines (lineMarginals). A cell's belief
// is the normalised product of its row and column messages. Messages are
// seeded from the unweighted line-count marginals, damped by a half at
// every update, and iterated to a fixed point. Decimation then fixes the
// most confident cells in batches, re-propagates exactly, and re-runs BP
// when the confident cells run out. A batch that contradicts is reverted
// and retried as a single cell; a single cell that contradicts is flipped
// (exact propagation makes the flip sound). When no cell is confident any
// more, the caller falls back to DFS.
//
// All of it is deterministic: fixed iteration counts, fixed thresholds,
// fixed tie-breaks by cell index, and work counted in line solves.
// ---------------------------------------------------------------------------

let bpRow = new Float64Array(0);
let bpCol = new Float64Array(0);
let bpBel = new Float64Array(0);
let bpAvg = new Float64Array(0);
let bpAvailable = false; // true once a BP run has filled bpBel for this puzzle
let bpQ = new Float64Array(0);
let bpTmp = new Float64Array(0);
let bpLine = new Int8Array(0);
let bpWays = new Float64Array(0);

function ensureBpScratch(W, H) {
  const n = W * H;
  if (bpRow.length < n) {
    bpRow = new Float64Array(n);
    bpCol = new Float64Array(n);
    bpBel = new Float64Array(n);
    bpAvg = new Float64Array(n);
  }
  const m = Math.max(W, H);
  if (bpQ.length < m) {
    bpQ = new Float64Array(m);
    bpTmp = new Float64Array(m);
    bpLine = new Int8Array(m);
    bpWays = new Float64Array(m);
  }
}

const clampQ = (v) => (v < 1e-3 ? 1e-3 : v > 1 - 1e-3 ? 1 - 1e-3 : v);
const combineMsgs = (r, c) => {
  const a = r * c;
  const b = (1 - r) * (1 - c);
  return a + b === 0 ? 0.5 : a / (a + b);
};

// The cavity message: lineMarginals weighs a placement by q for every
// cell it fills, including the target cell itself, but a factor's message
// to a cell must not contain that cell's own message from the other
// direction. If out is the full marginal and q the incoming message,
// the cavity odds are (out / (1 - out)) * ((1 - q) / q): the cell's own
// factor is divided back out. With q = 0.5 the cavity is the marginal
// itself, so the unweighted line-count seeds are already cavity messages.
const cavityMsg = (m, q) => {
  if (m <= 0) return 0;
  if (m >= 1) return 1;
  const odds = (m / (1 - m)) * ((1 - q) / q);
  return odds / (1 + odds);
};

// Runs BP on the current grid. Answers the belief array (module scratch,
// reused by the next call) or null when the work budget runs out. A
// weighted line solve counts 2 work units, a counting seed solve 1.
function beliefPropagation(p, grid, work, budget) {
  const W = p.width;
  const H = p.height;
  const N = W * H;
  ensureBpScratch(W, H);
  for (let i = 0; i < N; i++) {
    const v = grid[i] === F ? 1 : grid[i] === E ? 0 : 0.5;
    bpRow[i] = v;
    bpCol[i] = v;
    bpBel[i] = v;
  }
  // Seed: one unweighted line-count pass per line with unknowns.
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) {
      bpLine[x] = grid[y * W + x];
      if (bpLine[x] === U) unk++;
    }
    if (unk === 0) continue;
    if (++work.n > budget) return null;
    const total = lineCounts(bpLine.subarray(0, W), p.rows[y], bpWays);
    if (total > 0) {
      for (let x = 0; x < W; x++) {
        if (bpLine[x] === U) bpRow[y * W + x] = bpWays[x] / total;
      }
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) {
      bpLine[y] = grid[y * W + x];
      if (bpLine[y] === U) unk++;
    }
    if (unk === 0) continue;
    if (++work.n > budget) return null;
    const total = lineCounts(bpLine.subarray(0, H), p.cols[x], bpWays);
    if (total > 0) {
      for (let y = 0; y < H; y++) {
        if (bpLine[y] === U) bpCol[y * W + x] = bpWays[y] / total;
      }
    }
  }
  for (let i = 0; i < N; i++) {
    if (grid[i] === U) bpBel[i] = combineMsgs(bpRow[i], bpCol[i]);
  }
  // Iterate: rows read column messages, columns read the fresh row
  // messages, beliefs recombine both. Damping by 0.7 keeps the loopy
  // updates from oscillating, and information needs many hops to cross
  // a 60-70 grid, so the loop runs long. Beliefs are time-averaged
  // after a burn-in: on an oscillating run the average is far more
  // trustworthy than any single iterate (a cell that swings averages
  // near a half, a cell that stays put keeps its extreme value).
  // Answers the averaged beliefs, or the final beliefs when the run
  // converges before the burn-in ends.
  for (let i = 0; i < N; i++) bpAvg[i] = 0;
  let avgCount = 0;
  const burnIn = 15;
  for (let it = 0; it < 100; it++) {
    for (let y = 0; y < H; y++) {
      let unk = 0;
      for (let x = 0; x < W; x++) {
        bpLine[x] = grid[y * W + x];
        if (bpLine[x] === U) unk++;
      }
      if (unk === 0) continue;
      for (let x = 0; x < W; x++) bpQ[x] = clampQ(bpCol[y * W + x]);
      work.n += 2;
      if (work.n > budget) return null;
      lineMarginals(bpLine.subarray(0, W), p.rows[y], bpQ, bpTmp);
      for (let x = 0; x < W; x++) {
        if (bpLine[x] !== U) continue;
        const cav = cavityMsg(bpTmp[x], bpQ[x]);
        bpRow[y * W + x] = 0.7 * bpRow[y * W + x] + 0.3 * cav;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        bpLine[y] = grid[y * W + x];
        if (bpLine[y] === U) unk++;
      }
      if (unk === 0) continue;
      for (let y = 0; y < H; y++) bpQ[y] = clampQ(bpRow[y * W + x]);
      work.n += 2;
      if (work.n > budget) return null;
      lineMarginals(bpLine.subarray(0, H), p.cols[x], bpQ, bpTmp);
      for (let y = 0; y < H; y++) {
        if (bpLine[y] !== U) continue;
        const cav = cavityMsg(bpTmp[y], bpQ[y]);
        bpCol[y * W + x] = 0.7 * bpCol[y * W + x] + 0.3 * cav;
      }
    }
    let maxDelta = 0;
    for (let i = 0; i < N; i++) {
      if (grid[i] !== U) continue;
      const nb = combineMsgs(bpRow[i], bpCol[i]);
      const d = Math.abs(nb - bpBel[i]);
      if (d > maxDelta) maxDelta = d;
      bpBel[i] = nb;
    }
    if (it >= burnIn) {
      avgCount++;
      for (let i = 0; i < N; i++) {
        if (grid[i] === U) bpAvg[i] += bpBel[i];
      }
    }
    if (maxDelta < 3e-3) break;
  }
  if (avgCount > 0) {
    for (let i = 0; i < N; i++) {
      if (grid[i] === U) bpBel[i] = bpAvg[i] / avgCount;
    }
  }
  bpAvailable = true;
  return bpBel;
}

// The most confident unknown cells, at most maxBatch, each with
// |belief - 0.5| >= threshold, sorted by confidence descending, ties by
// cell index ascending. Answers [] when none is confident.
function pickConfident(grid, belief, maxBatch, threshold) {
  const cand = [];
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== U) continue;
    const conf = Math.abs(belief[i] - 0.5);
    if (conf >= threshold) cand.push(i);
  }
  cand.sort((a, b) => {
    const d = Math.abs(belief[b] - 0.5) - Math.abs(belief[a] - 0.5);
    return d !== 0 ? d : a - b;
  });
  return cand.length > maxBatch ? cand.slice(0, maxBatch) : cand;
}

// BP + decimation on a grid already propagated to a fixed point (so the
// caller has 'stuck'). Answers 'solved', 'contradiction', 'budget', or
// 'stuck' (beliefs exhausted; the caller falls back to DFS).
// Dirty flags for exactly the rows and columns a set of cells touches,
// so a trial propagation starts from the changed lines only.
function dirtyForCells(p, cells) {
  const W = p.width;
  const rows = new Uint8Array(p.height);
  const cols = new Uint8Array(p.width);
  for (const c of cells) {
    rows[(c / W) | 0] = 1;
    cols[c % W] = 1;
  }
  return { rows, cols };
}

function solveBig(p, grid, budget, work) {
  const N = grid.length;
  // Trials run on a copy: propagate writes deductions as it goes, so a
  // trial that ends in contradiction leaves a poisoned grid behind. The
  // copy is only kept when the trial settles without contradicting.
  const trial = new Int8Array(N);
  for (let round = 0; round < 60; round++) {
    const belief = beliefPropagation(p, grid, work, budget);
    if (belief === null) return 'budget';
    let unk0 = 0;
    for (let i = 0; i < N; i++) if (grid[i] === U) unk0++;
    let progressed = false;
    for (let inner = 0; inner < 300; inner++) {
      // Decimate only the extremely confident cells (belief >= 0.999):
      // at 0.99 a rare wrong belief poisons the whole grid, and one
      // wrong fix anywhere makes the rest of the search futile. The
      // cells between 0.99 and 0.999 are left to the search, which can
      // still decide them once the certain ones are fixed.
      const batch = pickConfident(grid, belief, 32, 0.499);
      if (batch.length === 0) break;
      trial.set(grid);
      for (const c of batch) trial[c] = belief[c] >= 0.5 ? F : E;
      const dd = dirtyForCells(p, batch);
      const r = propagate(p, trial, dd.rows, dd.cols, budget, work);
      if (r === 'budget') return 'budget';
      if (r === 'solved') {
        grid.set(trial);
        return 'solved';
      }
      if (r === 'stuck') {
        grid.set(trial);
        progressed = true;
        continue;
      }
      // The batch contradicts: retry its most confident cell alone.
      const top = batch[0];
      trial.set(grid);
      trial[top] = belief[top] >= 0.5 ? F : E;
      const dd2 = dirtyForCells(p, [top]);
      const r2 = propagate(p, trial, dd2.rows, dd2.cols, budget, work);
      if (r2 === 'budget') return 'budget';
      if (r2 === 'solved') {
        grid.set(trial);
        return 'solved';
      }
      if (r2 === 'stuck') {
        grid.set(trial);
        progressed = true;
        continue;
      }
      // The believed value is impossible: flip it.
      trial.set(grid);
      trial[top] = belief[top] >= 0.5 ? E : F;
      const dd3 = dirtyForCells(p, [top]);
      const r3 = propagate(p, trial, dd3.rows, dd3.cols, budget, work);
      if (r3 === 'budget') return 'budget';
      if (r3 === 'solved') {
        grid.set(trial);
        return 'solved';
      }
      if (r3 === 'stuck') {
        grid.set(trial);
        progressed = true;
        continue;
      }
      return 'contradiction';
    }
    let unk = 0;
    for (let i = 0; i < N; i++) if (grid[i] === U) unk++;
    if (unk === 0) {
      const dd = freshDirty(p);
      return propagate(p, grid, dd.rows, dd.cols, budget, work);
    }
    if (!progressed) break;
    // A round that fixes only a handful of cells is past its useful
    // life: the remaining unknowns are ones BP cannot call, and each
    // further round costs a full BP run for a few cells. Hand the rest
    // to the search, which still has the budget these rounds would eat.
    if (unk0 - unk < 8) break;
  }
  return 'stuck';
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

function solveOne(p, pool) {
  const grid = new Int8Array(p.width * p.height);
  const work = { n: 0 };
  bpAvailable = false; // beliefs belong to one puzzle only
  // Work budget, not the clock (determinism). The smaller tiers are
  // already won by propagation, probing and search, so they keep the old
  // formula, capped so the whole set stays well inside the 60 s wall
  // even on a slower container. The 60-70 tier gets the BP + decimation
  // path first, then the search fallback. Every puzzle also draws from
  // one shared pool for the whole set, so a single hard puzzle can never
  // eat the wall the other nine need: a puzzle that runs out of pool
  // answers with its partial grid, and the set still finishes.
  const area = p.width * p.height;
  if (area <= 2500) {
    const budget = Math.min(60000 + 100 * area, 150000, pool.remaining);
    const status = search(p, grid, budget, work);
    pool.remaining = Math.max(0, pool.remaining - work.n);
    return { grid, status, work: work.n };
  }
  const budget = Math.min(250000, pool.remaining);
  const dr = new Uint8Array(p.height).fill(1);
  const dc = new Uint8Array(p.width).fill(1);
  let status = propagate(p, grid, dr, dc, budget, work);
  if (status === 'solved' || status === 'budget') { pool.remaining = Math.max(0, pool.remaining - work.n); return { grid, status, work: work.n }; }
  if (status === 'contradiction') { pool.remaining = Math.max(0, pool.remaining - work.n); return { grid, status, work: work.n }; }
  const base = grid.slice();
  status = solveBig(p, grid, budget, work);
  if (status === 'solved' || status === 'budget') { pool.remaining = Math.max(0, pool.remaining - work.n); return { grid, status, work: work.n }; }
  if (status === 'contradiction') {
    // A decimation went wrong somewhere upstream; restart the search
    // from the grid as it was before decimation.
    grid.set(base);
  }
  // DFS fallback without the root probe: on a big grid a full probe pass
  // costs more than it settles. If the decimated grid turns out to be
  // unsatisfiable, retry from the pre-decimation grid.
  status = search(p, grid, budget, work, false);
  if (status === 'contradiction') {
    grid.set(base);
    status = search(p, grid, budget, work, false);
  }
  pool.remaining = Math.max(0, pool.remaining - work.n);
  return { grid, status, work: work.n };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  // One work pool for the whole set (see solveOne): about 850k line
  // solves, roughly 35 s here, so even a set that fights back finishes
  // well inside the 60 s wall.
  const pool = { remaining: 850000 };
  for (const id of readdirSync(I).sort()) {
    const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const { grid } = solveOne(p, pool);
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
