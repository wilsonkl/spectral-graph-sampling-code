# SKSG integration — implementation and design notes

SKSG = "Shine and Kempe Spectral Generation" (Shine & Kempe, *Generative Graph
Models based on Laplacian Spectra*), integrated as a competing method in
`./tables`.

Upstream: <https://github.com/alanadakotashine/spectral_generation>

**Status:** implemented; All datasets run the paper's full method, 
single-threaded, under a flat two-hour per-sample effort bar using 
Matlab's linprog (in dual-simplex mode) as the backend. The optional
Stiefel manifold optimization is always used, in line with our bias
to stick to default parameters for competing methods.

---

## 1. Environment

MATLAB **R2026a Update 4**, gcc 12 for MEX, Optimization Toolbox licensed.

**MATLAB startup costs ~13 s.** That exceeds a small sample's entire generation
cost, so it must never sit inside a timed region — see §5.

---

## 2. Upstream needs eight fixes to build and run

Upstream ships three files (`spectralGen.m`, `fiedRoundEigScore.c`,
`genEqualityConstraints.c`). It **does not compile as distributed**, and does
not run once it does. All fixes are applied by
`extern/setup_scripts/setup_sksg.sh`.

| # | Problem | Fix |
|---|---|---|
| 1 | `min()` used in `compAlpha`, defined nowhere — link error | → `fmin` (all args double) |
| 2 | Missing `{` at line ~230; the commented-out original above it ends in `{`. 23 gcc errors, 0 after | restore brace |
| 3 | **Memory leak**: `locations`, `data`, per-edge key doubles, and surviving `edgeLocs` never freed — ~30 MB per call, called from a `while` loop. One sample reached **724 GB RSS** (72% of a 1 TB shared machine) | pool the per-edge doubles; free all four at the end |
| 4 | `heap.h`/`heap.c` — the "modified" c-minheap the README names was never published | write our own (§3) |
| 5 | `spectralGen.m:222` calls `fiedRoundEigScore_2`; only `fiedRoundEigScore.c` ships. Signatures match exactly — a rename | `mex -output fiedRoundEigScore_2` |
| 6 | `cplexlp` — IBM CPLEX, an **undocumented** dependency whose MATLAB connector IBM discontinued | shim onto `linprog` (§4) |
| 7 | `1:size(ey2)` — non-scalar colon operand; older MATLAB silently took the first element | → `size(ey2,1)` |
| 8 | **`rng('shuffle')` at lines 169/321/628** reseeds from system entropy on every call — SKSG is unseedable and no run is reproducible | remove all three; `sksg_run.m` seeds once |

Fixes 1–3, 7, 8 live in `sksg_fixes.patch`; 4 and 6 are files we supply; 5 is a
build flag.

Fix 3 was verified **bit-identical on a fixed seed** (all six output artifacts)
and peak RSS across six samples fell from unbounded to 2.4 GB. Fix 8 was
verified by generating twice at seed 42 (identical) and once at 43 (different).

Together, 1–2 mean SKSG as published has never been built in its distributed
state; 3 means anyone who did run it at scale on shared hardware would have
taken the machine down; 8 means no published SKSG result is seed-reproducible.

---

## 3. The heap

`fiedRoundEigScore.c` includes `heap.h` then **redefines** `heap`/`heap_entry`
itself (lines 28–42). Three independent reasons the stock
`armon/c-minheap-indirect` cannot be used, all verified by compiling:

1. Including stock `heap.h` is a hard error (4 × redefinition).
2. Layouts differ in substance — stock reaches entries through a two-level
   lookup over `mmap`'d pages (`void** mapping_table`); the modified struct has
   a flat `heap_entry* table`. Stock code would dereference a `heap_entry*` as
   a page directory.
3. Stock defaults a NULL comparator to `compare_int_keys`; SKSG passes NULL
   with `double*` keys, so stock would misorder them **silently**.

Ours is a binary min-heap over a flat array with a double comparator.
`heap.h` declares **incomplete** types only, letting `fiedRoundEigScore.c`
complete them — defining them in the header reintroduces (1). Validated
standalone under ASan+UBSan.

`heap_destroy` must **not** free keys: two `heap_insert` call sites pass stack
addresses (`&eigDecrement_sub`).

---

## 4. CPLEX → linprog, pinned to dual-simplex

Two call sites (`genTemplate:80`, `genFractionalLp:117`). Positional signatures
agree exactly and only `x` is consumed at either, so the swap is mechanical.

**The algorithm is pinned to `dual-simplex-highs`** — stated explicitly rather
than left to linprog's default so the choice survives a default change. It is
the closest match to CPLEX (also a dual simplex by default), and it is what the
downstream construction expects: `genTemplate` feeds `x(1:n)` in as square-root
degrees, where a simplex *vertex* behaves very differently from an interior
point.

### Why not interior-point (tried, rejected)

Simplex stalls on Grid 900's `genTemplate` LP; interior-point solves the
identical instance in 2.9 s versus a 300 s failure. But applied uniformly it
roughly **halved** SKSG's success rate elsewhere:

| dataset | dual-simplex | interior-point |
|---|---|---|
| Airport | 0/2/**98** | 0/7/**93** |
| Email | 1/1/**98** | ~0/54/**45** |

Email's 54 interior-point failures were 31 × `All arguments must be
real-valued` and 23 × infeasible rounding LP. `genTemplate` hands `x(1:n)`
straight on as square-root degrees; the analytic-centre solution has the same
objective value but is not what the later stages tolerate.

Rescuing one dataset by degrading six understates the competing method, which
is the same class of error as misattributing a solver stall to the method —
just pointing the other way. So: keep simplex, report the failures.

A per-dataset fallback (simplex, then interior-point on failure) was considered
and rejected as too much machinery for a comparison baseline.

`interior-point-legacy` fails (`exitflag=-4`) on every dataset tried.

### The LP is ill-posed by construction

Where the solver fails, the honest reading is not "we needed a cleverer
solver". `LQ = Q*Lambda*Q'` with `Q` the configuration model's eigenvector
basis, which is **orthogonal** (it comes from `eig` of a symmetric matrix), so
`LQ` is *similar* to `Lambda` and carries the exemplar's normalized-Laplacian
spectrum exactly. Every connected graph's normalized Laplacian has a zero
eigenvalue. **`LQ` is therefore singular for every input**, and the equality
block `Aeq = [LQ, -I, 0]` inherits it. 

Measured with a one-off MATLAB conditioning probe (not retained), one
configuration-model draw each:

| dataset | n | cond(LQ) | min\|eig(LQ)\| | max eig | ‖QᵀQ−I‖ | spectrum match |
|---|---|---|---|---|---|---|
| CV_Ellis_Island | 247 | 1.7e16 | 6.2e−17 | 1.456 | 4.2e−14 | 8.2e−15 |
| Airport | 500 | 2.7e16 | 3.1e−16 | 1.738 | 7.1e−14 | 2.0e−14 |
| Grid 900 | 900 | 6.9e16 | 2.6e−15 | 2.000 | 1.4e−13 | 2.7e−14 |
| Euro Road | 1039 | 2.8e15 | 8.8e−17 | 1.996 | 1.5e−13 | 5.3e−14 |
| Email | 1133 | 4.2e15 | 4.8e−16 | 1.764 | 1.6e−13 | 2.5e−14 |
| CV_Roman_Forum | 1134 | 3.7e16 | 4.9e−17 | 1.533 | 1.7e−13 | 1.4e−14 |
| Wiki | 1872 | 3.7e15 | 1.4e−16 | 1.765 | 2.6e−13 | 4.8e−14 |
| Health | 2539 | 1.5e15 | 1.5e−15 | 1.783 | 3.6e−13 | 3.7e−14 |

`‖QᵀQ−I‖ ~ 1e−13` confirms `Q` is orthogonal to machine precision, and
"spectrum match" is `‖eig(LQ) − spec(exemplar)‖∞ ~ 1e−14`, confirming the
similarity argument numerically.

So conditioning of 1e15–1e17 is **not a property of these particular graphs** —
it is what the method's own formulation produces for any input. A
solver failing on such an instance is a symptom of an ill-posed design, and
that is what the failure counts in the `t/f/s` column are reporting.

---

## 5. Reporting design (settled)

### Effort bar: flat 2 hours per sample

`SKSG_SAMPLE_TIMEOUT_SEC = 2*3600`. A draw that has not produced a graph within
it is killed (whole process group) and counted as a timeout.

Deliberately flat, **not** adaptive. An earlier design killed at `k ×` the
running median; it was harder to state, and gave a different effective limit on
every dataset, making the reported counts incomparable across rows. A single
stated bar is one sentence to describe, bounds compute exactly
(≤ `NUM_SAMPLES × 2 h` per dataset), and lets a reader interpret the status
column directly.

Some limit is required: SKSG can enter a non-terminating state — one Airport
draw spun at 100% CPU for 15 h while its 99 siblings finished.

### Table 1: `t/f/s` status column (SKSG only)

`timeouts / failures / successes`, always summing to the draws attempted, e.g.
`12/7/81`. Table 1 is therefore **ragged**: SKSG occupies three columns, every
other method two. Spans and `\cmidrule` ranges derive from `_ncols()` so header
and body cannot drift.

This column is what makes a cell's mean interpretable — a row resting on one
sample is otherwise indistinguishable from one resting on a hundred.

### Timing table: `>` prefix

SKSG timing cells report **all** runs. The reported time includes what
timed-out draws consumed — they genuinely cost that, and excluding them would
report `0.0s` for a dataset where nothing finishes, the opposite of the truth.
Any cell with ≥1 timeout is prefixed `$>$`, a strict lower bound: completing
those draws costs strictly more than shown.

SKSG is single-threaded everywhere and has **no 20-thread column** (no fit
phase, so a parallel column shows nothing the single-thread one does not);
`timing_methods_for()` makes that block ragged.

### No per-dataset special cases

Every dataset runs the paper's full method (`optFlag=1`). An earlier design ran
CV_Ellis_Island ablated at `optFlag=0` to dodge its LP infeasibility; that
reported a different algorithm in the same column. With `t/f/s` making failures
legible, a high infeasible count is the honest reading.

### Sampling

100 samples per dataset via a **work queue** of 50 MATLAB processes, each
generating one sample at a time. Static chunking is a trap here: per-sample cost
varies by more than 10× (Airport drew a 1400 s sample against a 65 s mean), so a
fixed k-sample chunk makes trial wall-clock k × the slowest draw.

This is pure scheduling — `sksg_run.m` measures each generation with `tic`/`toc`
inside MATLAB and the wrapper sums them, so the reported figure stays a
serial-equivalent single-thread cost regardless of fan-out. **Never** time the
subprocess from Python; 13 s of startup would be charged to SKSG.

---

## 6. Vertex correspondence (verified, do not remove)

`table1_quality/run.py::_score_H` computes ‖G‖_{G*} as a weighted symmetric difference
indexed **by node id**, so sample vertex *i* must correspond to exemplar vertex
*i*. Wrong ids give plausible-looking but meaningless numbers — no crash.

Two mechanisms protect it:
- the wrapper feeds SKSG a pre-LCC-restricted, `0..n-1`-relabelled GML;
- the patch makes `recordSpec` emit surviving original indices, because it
  deletes zero-degree vertices and renumbers before writing. **Not
  hypothetical**: on the first smoke test one sample returned 246 vertices of
  247.

`get_adjacency_matrix.m` indexes rows by **position in the file**, not node id,
so `_write_gml` emits nodes in explicit ascending order and omits labels
(`read_gml.m` flattens newlines and splits on spaces).

**No permutation is introduced.** `configurationModel` builds stubs per vertex;
the Stiefel retraction is a *right*-multiplication (`XP = (X+EP)*inv(sCP)`)
acting on X's column space, leaving the row index untouched; `genTemplate` is
diagonal conjugation. The `perm` variables permute columns (eigenvectors), not
rows.

### Cross-method null comparison

Airport, 3 samples/method, 25 random relabellings each
(a one-off null-comparison script, not retained):

| method | degree corr | seminorm true | null | % below null |
|---|---|---|---|---|
| ours | −0.119 | 51.2 | 64.7 | 20.8% |
| sgf | +0.047 | 52.4 | 66.2 | 20.8% |
| cell | +0.065 | 52.1 | 64.4 | 19.1% |
| sksg | **+0.971** | 55.6 | 64.8 | 14.3% |

1. **SKSG is the only method preserving the degree sequence per vertex** — it
   starts from a configuration model on the exact degree sequence. It is
   solving a more constrained problem (degree-preserving *and*
   spectrum-matching).
2. **‖G‖_{G*} is a reasonably like-for-like comparison**: all four land in
   14–21% below their permutation null.

---

## 7. Known SKSG failure modes

Four distinct ones observed, all counted in `t/f/s`:

1. **LP infeasibility** (`Index exceeds array bounds` at `E(tri==1)=x(1:q)` —
   SKSG ignores `exitflag` and indexes into an empty `x`). Genuine, not a
   substitution artefact: a **zero-objective feasibility solve also returns
   −2**, so the constraint set is empty; all three algorithms agree; relaxing
   `ConstraintTolerance` does not help. Worst on CV_Ellis_Island (66.8%
   edge-dense — at that saturation the degree-preserving rounding LP has no
   headroom) but **also seen on the sparsest graph, Euro Road**, so it is not
   confined to dense inputs.
2. `All arguments must be real-valued.`
3. `Arrays have incompatible sizes for this operation.`
4. **Non-termination** — bounded now by the effort bar.

Our shim warns on `exitflag ~= 1` so a failed solve is visible rather than
surfacing as an opaque bounds error.

Health is the extreme case: over 84 completed samples its per-sample cost was
3.15–13.5 h (median 5.2 h) and **zero** finished within 2 h, so it reports
`100/0/0`. That is a result about the method, not a measurement artifact.
Per-sample timings were recorded during that run; the summary above is what
survives here.

---

## 8. Files

Ours, tracked:
```
extern/sksg_support/heap.h heap.c    hand-written min-heap (§4)
extern/sksg_support/cplexlp.m        CPLEX -> linprog, interior-point (§5)
extern/sksg_support/build_mex.m      MEX build incl. the _2 rename
extern/sksg_support/sksg_run.m       per-sample driver; internal tic/toc timing
extern/setup_scripts/setup_sksg.sh   clone + vendor + patch + build
extern/setup_scripts/sksg_fixes.patch  vendor fixes 1,2,3,7,8
extern/driver_scripts/sksg_wrapper.py  SKSGWrapper (work queue, effort bar)
```
`extern/SKSG/` is gitignored — a build directory assembled by the setup script,
which is why our sources live in `extern/sksg_support/` and are copied in.

`spectralGen(graphFile, outputFile, numOptSteps, numGraphs, optFlag)` — the
upstream README calls it `spectralGeneration`. `outputFile` is a *directory*;
per graph it writes `specGen_<i>.csv`, `specGenSpectrum_<i>.txt`, and (from our
patch) `specGenNodes_<i>.txt`.

