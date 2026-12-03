// Nonogram solver: line constraint propagation (exact DP over placements) +
// depth-first search on the most constrained line. Dependency-free, pure
// TypeScript with erasable syntax only (Node 22 runs it as main.ts).
//
// Method (written from scratch; standard nonogram techniques):
//   - Each row/column is solved exactly by a forward/backward DP over its
//     block placements, with placement counts capped at 64. A cell forced to
//     one value in every consistent placement is fixed; a line with zero
//     consistent placements is a contradiction.
//   - Propagation runs over a dirty-line queue to a fixed point.
//   - When propagation stalls, branch on a cell of the line with the fewest
//     consistent placements (>1), most balanced split first, filled first.
//   - All search decisions come from fixed deterministic counters (line
//     solves, DFS nodes). No randomness, no wall-clock decisions. The only
//     wall-clock use is a last-resort guard that stops work near the 45 s
//     mark so a valid-format grid is still written for every instance.
//
// Input:  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
// Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// puzzle.txt: "<width> <height>", height row-clue lines, width col-clue
// lines; an empty clue is "0". solution.txt: height lines of width chars,
// '#' filled / '.' empty, newline after each line.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Placement counts above this are all treated as "many" (64). */
const CAP = 64;

/** Deterministic work budgets. Calibrated so the practice set finishes far
 *  inside the 60 s wall on one CPU; see dev/bench notes. Overridable via
 *  env for tuning (MAKEFUN_NODE_CAP, MAKEFUN_LINE_CAP). */
const TOTAL_LINE_SOLVES_CAP = Number(process.env.MAKEFUN_LINE_CAP ?? 4_000_000);
const PER_PUZZLE_NODE_CAP = Number(process.env.MAKEFUN_NODE_CAP ?? 5_000);
/** Line solves allowed for one puzzle: a hard puzzle must fail fast so the
 *  rest of the set still gets its turn. */
const PER_PUZZLE_LINE_CAP = Number(process.env.MAKEFUN_PUZZLE_LINE_CAP ?? 150_000);
/** Line solves the root full-probe may spend on one puzzle. */
const PROBE_LINE_CAP = Number(process.env.MAKEFUN_PROBE_LINE_CAP ?? 100_000);
/** Last-resort wall-clock guard (ms). Never the normal path. */
const WALL_GUARD_MS = 45_000;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Shared run state: deterministic counters plus the wall guard. */
interface Run {
  lineSolves: number;
  startMs: number;
  abortAll: boolean;
}

/** Scratch buffers reused by the line DP (max line length 70, max blocks ~35). */
interface Scratch {
  f: Int32Array;
  g: Int32Array;
  pe: Int32Array;
  line: Int8Array;
  emptyWays: Int32Array;
  filledWays: Int32Array;
  diff: Int32Array;
}

function makeScratch(nMax: number, kMax: number): Scratch {
  const cells = (nMax + 1) * (kMax + 1);
  return {
    f: new Int32Array(cells),
    g: new Int32Array(cells),
    pe: new Int32Array(nMax + 1),
    line: new Int8Array(nMax),
    emptyWays: new Int32Array(nMax),
    filledWays: new Int32Array(nMax),
    diff: new Int32Array(nMax + 1),
  };
}

/**
 * Exact line solve by forward/backward DP over placements, counts capped
 * at CAP. Fills scratch.emptyWays / scratch.filledWays (per cell: number
 * of consistent placements where the cell is empty / filled, capped).
 * Returns the total number of consistent placements (capped), or -1 when
 * the line contradicts its known cells.
 */
function lineSolve(
  known: Int8Array,
  n: number,
  clue: number[],
  sc: Scratch,
): number {
  const k = clue.length;
  const W = k + 1;
  const { f, g, pe, emptyWays, filledWays, diff } = sc;

  for (let i = 0; i < n; i++) pe[i + 1] = pe[i] + (known[i] === EMPTY ? 1 : 0);
  const noEmpty = (s: number, e: number): boolean => pe[e] - pe[s] === 0;

  // Forward DP: f[i][j] = ways to place the first j blocks in cells [0, i).
  for (let j = 0; j <= k; j++) f[j] = 0;
  f[0] = 1;
  for (let i = 1; i <= n; i++) {
    f[i * W] = known[i - 1] !== FILLED ? f[(i - 1) * W] : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (known[i - 1] !== FILLED) v += f[(i - 1) * W + j];
      const b = clue[j - 1]!;
      const s = i - b;
      if (s >= 0 && noEmpty(s, i) && (s === 0 || known[s - 1] !== FILLED)) {
        v += s === 0 ? (j === 1 ? 1 : 0) : f[(s - 1) * W + (j - 1)];
      }
      f[i * W + j] = v > CAP ? CAP : v;
    }
  }
  const total = f[n * W + k];
  if (total === 0) return -1;

  // Backward DP: g[i][j] = ways to place blocks j..k-1 in cells [i, n).
  for (let j = 0; j <= k; j++) g[n * W + j] = 0;
  g[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    g[i * W + k] = known[i] !== FILLED ? g[(i + 1) * W + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (known[i] !== FILLED) v += g[(i + 1) * W + j];
      const b = clue[j]!;
      const e = i + b;
      if (e <= n && noEmpty(i, e) && (e === n || known[e] !== FILLED)) {
        v += e === n ? (j === k - 1 ? 1 : 0) : g[(e + 1) * W + (j + 1)];
      }
      g[i * W + j] = v > CAP ? CAP : v;
    }
  }

  // Per-cell ways: empty = sum_j f[p][j] * g[p+1][j] (p empty in the placement).
  for (let p = 0; p < n; p++) {
    if (known[p] === FILLED) {
      emptyWays[p] = 0;
      continue;
    }
    let s = 0;
    for (let j = 0; j <= k; j++) {
      s += f[p * W + j] * g[(p + 1) * W + j];
      if (s >= CAP) {
        s = CAP;
        break;
      }
    }
    emptyWays[p] = s;
  }

  // Per-cell ways: filled = sum over blocks j and starts s covering p of
  // prefixWays(s, j) * suffixWays(s + b, j + 1), via a difference array.
  for (let p = 0; p <= n; p++) diff[p] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= n; s++) {
      if (!noEmpty(s, s + b)) continue;
      if (s > 0 && known[s - 1] === FILLED) continue;
      if (s + b < n && known[s + b] === FILLED) continue;
      const pre = s === 0 ? (j === 0 ? 1 : 0) : f[(s - 1) * W + j];
      if (pre === 0) continue;
      const suf = s + b === n ? (j + 1 === k ? 1 : 0) : g[(s + b + 1) * W + (j + 1)];
      if (suf === 0) continue;
      let w = pre * suf;
      if (w > CAP) w = CAP;
      diff[s] += w;
      diff[s + b] -= w;
    }
  }
  let acc = 0;
  for (let p = 0; p < n; p++) {
    acc += diff[p];
    filledWays[p] = acc > CAP ? CAP : acc;
  }
  return total;
}

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rowClues = lines.slice(1, 1 + height!).map(clue);
  const colClues = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rowClues, colClues };
}

/** Per-puzzle solver state. */
class Solver {
  readonly W: number;
  readonly H: number;
  readonly rowClues: number[][];
  readonly colClues: number[][];
  readonly sc: Scratch;
  readonly run: Run;
  nodes = 0;
  aborted = false;
  lineStart = 0;
  probedRoot = false;
  nodeCap = PER_PUZZLE_NODE_CAP;

  constructor(p: Puzzle, run: Run) {
    this.W = p.width;
    this.H = p.height;
    this.rowClues = p.rowClues;
    this.colClues = p.colClues;
    this.run = run;
    const nMax = Math.max(this.W, this.H);
    let kMax = 0;
    for (const c of [...p.rowClues, ...p.colClues]) kMax = Math.max(kMax, c.length);
    this.sc = makeScratch(nMax, kMax);
  }

  /** Extract one line's known cells into scratch.line. */
  private extract(grid: Int8Array, lineId: number): { n: number; clue: number[] } {
    const { W, H } = this;
    if (lineId < H) {
      const n = W;
      const base = lineId * W;
      for (let x = 0; x < W; x++) this.sc.line[x] = grid[base + x]!;
      return { n, clue: this.rowClues[lineId]! };
    }
    const x = lineId - H;
    const n = H;
    for (let y = 0; y < H; y++) this.sc.line[y] = grid[y * W + x]!;
    return { n, clue: this.colClues[x]! };
  }

  private checkGuard(): void {
    if (this.run.lineSolves % 1024 === 0 && Date.now() - this.run.startMs > WALL_GUARD_MS) {
      this.run.abortAll = true;
    }
  }

  /**
   * Propagate over the dirty-line queue to a fixed point. `placements`
   * records each line's current consistent-placement count (capped).
   * Returns false on contradiction or abort.
   */
  private propagate(
    grid: Int8Array,
    queue: number[],
    inQueue: Uint8Array,
    placements: Int32Array,
  ): boolean {
    const { W, H } = this;
    let head = 0;
    while (head < queue.length) {
      const lineId = queue[head++]!;
      inQueue[lineId] = 0;
      const { n, clue } = this.extract(grid, lineId);
      this.run.lineSolves++;
      if (this.run.lineSolves - this.lineStart > PER_PUZZLE_LINE_CAP) {
        this.aborted = true;
        return false;
      }
      this.checkGuard();
      if (this.run.abortAll || this.aborted) return false;
      const total = lineSolve(this.sc.line, n, clue, this.sc);
      if (total < 0) return false;
      placements[lineId] = total;
      const isRow = lineId < H;
      for (let p = 0; p < n; p++) {
        if (this.sc.line[p] !== UNKNOWN) continue;
        const fw = this.sc.filledWays[p]!;
        const ew = this.sc.emptyWays[p]!;
        let val = UNKNOWN;
        if (fw === 0 && ew === 0) return false; // cannot happen when total > 0
        if (fw === 0) val = EMPTY;
        else if (ew === 0) val = FILLED;
        if (val === UNKNOWN) continue;
        let idx: number;
        let cross: number;
        if (isRow) {
          idx = lineId * W + p;
          cross = H + p;
        } else {
          idx = p * W + (lineId - H);
          cross = p;
        }
        grid[idx] = val;
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      }
    }
    return true;
  }

  /** Verify a complete grid against every clue. */
  private verify(grid: Int8Array): boolean {
    const { W, H } = this;
    const blocks = (cells: number[]): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      const cells: number[] = [];
      for (let x = 0; x < W; x++) cells.push(grid[y * W + x]!);
      if (!same(blocks(cells), this.rowClues[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const cells: number[] = [];
      for (let y = 0; y < H; y++) cells.push(grid[y * W + x]!);
      if (!same(blocks(cells), this.colClues[x]!)) return false;
    }
    return true;
  }

  /**
   * The most constrained line with unknown cells: fewest consistent
   * placements, then fewest unknowns, then lowest line id (deterministic).
   * Returns -1 when no line has unknown cells.
   */
  private chooseLine(grid: Int8Array, placements: Int32Array): number {
    const { W, H } = this;
    let bestLine = -1;
    let bestCount = Infinity;
    let bestUnknowns = Infinity;
    for (let lineId = 0; lineId < H + W; lineId++) {
      const isRow = lineId < H;
      const n = isRow ? W : H;
      let unknowns = 0;
      if (isRow) {
        const base = lineId * W;
        for (let x = 0; x < n; x++) if (grid[base + x] === UNKNOWN) unknowns++;
      } else {
        const x = lineId - H;
        for (let y = 0; y < n; y++) if (grid[y * W + x] === UNKNOWN) unknowns++;
      }
      if (unknowns === 0) continue;
      const c = placements[lineId]!;
      if (c < bestCount || (c === bestCount && unknowns < bestUnknowns)) {
        bestCount = c;
        bestUnknowns = unknowns;
        bestLine = lineId;
      }
    }
    return bestLine;
  }

  /**
   * Pick the branch cell: the most constrained line, and inside it the
   * unknown cell whose filled/empty split is most even.
   * Returns the flat grid index and its row/col line ids.
   */
  private pickBranch(
    grid: Int8Array,
    placements: Int32Array,
  ): { idx: number; rowLine: number; colLine: number } {
    const { W, H } = this;
    const bestLine = this.chooseLine(grid, placements);
    // Re-run the DP on the chosen line for its per-cell split.
    const { n, clue } = this.extract(grid, bestLine);
    lineSolve(this.sc.line, n, clue, this.sc);
    let bestPos = -1;
    let bestDiff = Infinity;
    for (let p = 0; p < n; p++) {
      if (this.sc.line[p] !== UNKNOWN) continue;
      const d = Math.abs(this.sc.filledWays[p]! - this.sc.emptyWays[p]!);
      if (d < bestDiff) {
        bestDiff = d;
        bestPos = p;
      }
    }
    if (bestLine < H) {
      return { idx: bestLine * W + bestPos, rowLine: bestLine, colLine: H + bestPos };
    }
    return { idx: bestPos * W + (bestLine - H), rowLine: bestPos, colLine: bestLine };
  }

  /** Count unknown cells in a grid. */
  private countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  /** Re-propagate the whole grid (all lines dirty). False on contradiction/abort. */
  private propagateAll(grid: Int8Array, placements: Int32Array): boolean {
    const { H, W } = this;
    const iq = new Uint8Array(H + W);
    const all: number[] = [];
    for (let l = 0; l < H + W; l++) {
      all.push(l);
      iq[l] = 1;
    }
    return this.propagate(grid, all, iq, placements);
  }

  /**
   * Probe one pass over the given cells (flat indices): for each unknown
   * cell try both values with propagation; a value that contradicts forces
   * the other one (adopting the surviving trial's whole grid); when
   * neither contradicts, cells both trials agree on are forced.
   * Returns 'ok', 'contradiction', 'solved' (a trial solved the puzzle),
   * or 'stalled' (abort / probe work cap hit).
   */
  private probeCells(grid: Int8Array, placements: Int32Array, cells: number[]): string {
    const { W, H } = this;
    for (const cell of cells) {
      if (this.run.abortAll || this.aborted) return 'stalled';
      if (this.run.lineSolves - this.lineStart > PROBE_LINE_CAP) return 'stalled';
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0;
      const x = cell % W;
      const rowLine = y;
      const colLine = H + x;
      let gFilled: Int8Array | null = null;
      let gEmpty: Int8Array | null = null;
      let contraFilled = false;
      let contraEmpty = false;
      for (const val of [FILLED, EMPTY]) {
        const g2 = grid.slice();
        g2[cell] = val;
        const p2 = placements.slice();
        const iq = new Uint8Array(H + W);
        iq[rowLine] = 1;
        iq[colLine] = 1;
        const ok = this.propagate(g2, [rowLine, colLine], iq, p2);
        if (!ok) {
          if (this.run.abortAll || this.aborted) return 'stalled';
          if (val === FILLED) contraFilled = true;
          else contraEmpty = true;
          continue;
        }
        let complete = true;
        for (let i = 0; i < g2.length; i++) {
          if (g2[i] === UNKNOWN) {
            complete = false;
            break;
          }
        }
        if (complete) {
          if (this.verify(g2)) {
            grid.set(g2);
            return 'solved';
          }
          if (val === FILLED) contraFilled = true;
          else contraEmpty = true;
          continue;
        }
        if (val === FILLED) gFilled = g2;
        else gEmpty = g2;
      }
      if (contraFilled && contraEmpty) return 'contradiction';
      if (contraFilled || contraEmpty) {
        grid.set(contraFilled ? gEmpty! : gFilled!);
        continue;
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gFilled![i] !== UNKNOWN && gFilled![i] === gEmpty![i]) {
          grid[i] = gFilled![i];
        }
      }
    }
    return 'ok';
  }

  /**
   * Full probing at the root (standard trial-and-error with intersection).
   * First a sample pre-check over up to 400 spread-out unknown cells: if
   * it forces nothing, the puzzle is probe-resistant. Then full passes
   * until one moves nothing. Returns 'solved', 'stalled', or
   * 'contradiction'. Whenever probing stalls having resolved under 2% of
   * the starting unknowns, the DFS node budget is slashed so the puzzle
   * fails fast instead of burning the set's time.
   */
  private fullProbe(grid: Int8Array, placements: Int32Array): string {
    const unknownsAtStart = this.countUnknown(grid);
    if (unknownsAtStart === 0) return 'solved';
    const stall = (): string => {
      if (this.countUnknown(grid) > 0.98 * unknownsAtStart) this.nodeCap = 300;
      return 'stalled';
    };
    // Sample pre-check.
    const allUnknown: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) allUnknown.push(i);
    const SAMPLE = 400;
    const sample: number[] = [];
    if (allUnknown.length <= SAMPLE) {
      sample.push(...allUnknown);
    } else {
      const stride = allUnknown.length / SAMPLE;
      for (let k = 0; k < SAMPLE; k++) sample.push(allUnknown[Math.floor(k * stride)]!);
    }
    let st = this.probeCells(grid, placements, sample);
    if (st === 'contradiction') return 'contradiction';
    if (st === 'solved') return 'solved';
    if (st === 'ok') {
      if (!this.propagateAll(grid, placements)) {
        if (this.run.abortAll || this.aborted) return 'stalled';
        return 'contradiction';
      }
      if (this.countUnknown(grid) === unknownsAtStart) {
        this.nodeCap = 300;
        return 'stalled';
      }
      if (this.countUnknown(grid) === 0) return 'solved';
    } else {
      return stall();
    }
    // Full passes over all unknown cells until one moves nothing.
    let pass = 0;
    for (;;) {
      if (this.run.abortAll || this.aborted) return 'stalled';
      if (this.run.lineSolves - this.lineStart > PROBE_LINE_CAP) return stall();
      const before = this.countUnknown(grid);
      if (before === 0) return 'solved';
      const cells: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
      st = this.probeCells(grid, placements, cells);
      if (st === 'contradiction') return 'contradiction';
      if (st === 'solved') return 'solved';
      if (st === 'stalled') return stall();
      if (!this.propagateAll(grid, placements)) {
        if (this.run.abortAll || this.aborted) return 'stalled';
        return 'contradiction';
      }
      const after = this.countUnknown(grid);
      if (after === 0) return 'solved';
      pass++;
      if (pass === 1 && after > 0.98 * unknownsAtStart) {
        this.nodeCap = 300;
        return 'stalled';
      }
      if (after === before) return stall();
    }
  }

  /** Depth-first search with propagation. `grid` is owned by this call. */
  private search(
    grid: Int8Array,
    dirty: number[],
    placements: Int32Array,
  ): boolean {
    if (this.run.abortAll || this.aborted) return false;
    this.nodes++;
    if (this.nodes > this.nodeCap) {
      this.aborted = true;
      return false;
    }
    const inQueue = new Uint8Array(this.H + this.W);
    const queue = [...dirty];
    for (const l of queue) inQueue[l] = 1;
    if (!this.propagate(grid, queue, inQueue, placements)) return false;

    // Full probing runs once, at the root: it is where the big win is
    // (it can collapse thousands of unknowns to dozens). Deeper nodes use
    // propagation + DFS only, so a probe-resistant puzzle fails fast.
    if (!this.probedRoot) {
      this.probedRoot = true;
      const r = this.fullProbe(grid, placements);
      if (r === 'contradiction') return false;
      if (r === 'solved') return this.verify(grid);
      if (this.run.abortAll || this.aborted) return false;
    }
    let anyUnknown = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        anyUnknown = true;
        break;
      }
    }
    if (!anyUnknown) return this.verify(grid);

    const { idx, rowLine, colLine } = this.pickBranch(grid, placements);
    for (const val of [FILLED, EMPTY]) {
      const g2 = grid.slice();
      g2[idx] = val;
      const p2 = placements.slice();
      if (this.search(g2, [rowLine, colLine], p2)) {
        grid.set(g2);
        return true;
      }
      if (this.run.abortAll || this.aborted) return false;
    }
    return false;
  }

  /** Solve; returns the grid (complete on success, partial otherwise). */
  solve(): { grid: Int8Array; solved: boolean; nodes: number } {
    this.lineStart = this.run.lineSolves;
    const grid = new Int8Array(this.W * this.H);
    const placements = new Int32Array(this.H + this.W);
    const allLines: number[] = [];
    for (let l = 0; l < this.H + this.W; l++) allLines.push(l);
    const solved = this.search(grid, allLines, placements);
    return { grid, solved, nodes: this.nodes };
  }
}

function gridToText(grid: Int8Array, W: number, H: number): string {
  const rows: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

function emptyGridText(W: number, H: number): string {
  return Array.from({ length: H }, () => '.'.repeat(W)).join('\n') + '\n';
}

function main(): void {
  const run: Run = { lineSolves: 0, startMs: Date.now(), abortAll: false };
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const outDir = join(OUTPUT_DIR, id);
    try {
      if (run.abortAll || run.lineSolves > TOTAL_LINE_SOLVES_CAP) {
        // Out of budget: still write a valid-format grid for every instance.
        const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
        const [w, h] = text.trim().split('\n')[0]!.split(' ').map(Number);
        mkdirSync(outDir, { recursive: true });
        writeFileSync(join(outDir, 'solution.txt'), emptyGridText(w!, h!));
        console.error(`${id}: skipped (budget guard), wrote empty grid`);
        continue;
      }
      const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
      const t0 = Date.now();
      const solver = new Solver(puzzle, run);
      const { grid, solved, nodes } = solver.solve();
      const ms = Date.now() - t0;
      let unknowns = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
      mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, 'solution.txt'), gridToText(grid, puzzle.width, puzzle.height));
      console.error(
        `${id}: ${puzzle.width}x${puzzle.height} ${solved ? 'SOLVED' : 'unsolved'} ` +
          `nodes=${nodes} lineSolves=${run.lineSolves} unknowns=${unknowns} ${ms}ms`,
      );
    } catch (e) {
      console.error(`${id}: error ${(e as Error).message}, wrote empty grid`);
      try {
        const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
        const [w, h] = text.trim().split('\n')[0]!.split(' ').map(Number);
        mkdirSync(outDir, { recursive: true });
        writeFileSync(join(outDir, 'solution.txt'), emptyGridText(w!, h!));
      } catch {
        // If even the size cannot be read, there is nothing to write.
      }
    }
  }
  console.error(`total lineSolves=${run.lineSolves} wall=${Date.now() - run.startMs}ms`);
}

main();
