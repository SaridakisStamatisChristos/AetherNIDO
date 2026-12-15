# Expansion campaign evidence ledger

Reference: 8f11a070c0201705d186946ec3cc9b9a8f5d62ed (8/8 qualification jobs).
The preserved reference branch is reference/nido-pre-expansion. Main contains
the historical prototype until promotion. Evidence from earlier commits is
not transferred to the final candidate without fresh CI.

| Gate | Implementation / acceptance |
|---|---|
| K1 | Native bounded scalar full covariance CMA-ES and PSO; exact-budget tests |
| K2 | Native JADE/SHADE/L-SHADE-style variants; exact budgets and BBOB |
| K3 | Optional DEAP MO-CMA-ES; adapter and differential evaluation tests |
| K4 | Optional pymoo SMS-EMOA/RVEA; exact-budget tests |
| K5 | Truncated MC-EHVI candidate and ParEGO comparison; no superiority claim |
| L1 | C++ exact multidimensional rank kernel, O(N) space; oracle tests |
| L2 | Native 2D Fenwick rank sweep; oracle tests |
| L3 | Vectorized offspring, explicit x86-64 SSE2 comparisons, optional bounded parallel ranking |
| L4 | Threaded and batch callbacks; no guaranteed multicore speedup |
| L5 | Optional CuPy GPU array bridge; hardware qualification outstanding |
| M1 | Dimension/budget-aware router |
| M2 | UCB allocation between shared-population operators |
| M3 | Diversity observations and stagnation-triggered random exploration |
| M4 | Exact budget, adaptive allocation ledger |
| M5 | Shared-history evolutionary/GP hybrid search |
| N1 | Continuous, integer, binary, categorical variables |
| N2 | Mixed decoded design deduplication |
| N3 | Inequality and tolerance-based equality constraints |
| N4 | Permutation-native crossover and mutation |
| N5 | Fixed scenario robust objectives and worst-case residuals |
| O1 | Low/high fidelity screening with high-only returned evidence |
| O2 | Sequential variance-driven active learning |
| O3 | Jansen Sobol sensitivity and nominal GP uncertainty intervals |
| O4 | Out-of-fold constant/linear/GP selection |
| O5 | Bounded parameter identification and Latin hypercube design |
| P1 | Actual Physics and Circuit source APIs, pinned |
| P2 | Actual Optics and Materials source APIs, pinned |
| P3 | Actual Fluid and Control source APIs, pinned |
| P4 | Actual AetherGrid approved grid_search profile, pinned |
| P5 | Explicit remote Grid SDK adapter; real deployed worker unavailable for CI |
| Q1 | Restricted numeric mathematical problem designer |
| Q2 | Interactive objective projection and export |
| Q3 | Live evaluation and convergence observations |
| Q4 | Bounded persistent experiment comparison and recovery |
| Q5 | Loopback browser app and real Chromium workflow |
| R1 | Selected ZDT/DTLZ/WFG/UF and official IOH BBOB workloads |
| R2 | Pinned pymoo/DEAP/pagmo/BoTorch comparisons |
| R3 | Paired sign tests with Holm correction; limited five-seed power |
| R4 | Frozen objective-quality regression floors, timing recorded but not gated |
| R5 | Build/install/test release-candidate distributions and manually gated GitHub release; promotion separate |

Limitations: the suite is representative, not exhaustive; GPU and real remote
Grid deployment need user hardware and credentials; numerical rank kernel
uses explicit SSE2 on x86-64 and portable scalar fallback; parallel ranking
uses standard C++ threads, with a 64 MiB predecessor-bitset bound. Hybrid and scalar algorithm variants are not claimed
as exact reproduction of every original paper or best-in-class. The UI is
local and limited to trusted built-ins and restricted mathematical expressions,
not a CAD or arbitrary-code environment. Scientific examples are models, not
engineering certification. All gates require actual CI evidence for their
applicable scope; a committed implementation is not a pass.
