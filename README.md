# AetherNIDO

Neutral Inverse Design Orchestrator — offline CPU-first scientific inverse design, scalar and multiobjective optimization.

The recovered historical prototype is preserved in archive/. The modern implementation is independent of it and does not use pickle, an LLM, or a cloud service.

## Quick start

    python -m pip install -e '.[test]'
    python -m pytest
    nido --problem zdt1 --algorithm nsga2 --generations 100 --checkpoint runs/state.json
    nido --problem zdt1 --algorithm nsga2 --generations 200 --checkpoint runs/state.json --resume

## Contract

Problem specifies finite strict box bounds, a deterministic objective callback returning a finite vector, optional constraint residuals (g <= 0), and objective directions (+1 minimize, -1 maximize). Constraint dominance prefers feasible candidates, then smaller summed positive violation; feasible candidates use Pareto dominance. All operators work in normalized coordinates. Results return original coordinates and objective directions, including violation values if the problem is infeasible.

Native NSGA-II uses rank/crowding tournaments, bounded SBX and polynomial mutation. DE uses rand/1/bin with shared Pareto environmental selection (not GDE3 or a claim of faithful MOEA/D). Random sampling with the same survival rule is an equal-budget baseline. Exact 2D hypervolume and IGD are available for minimization metrics. Threaded callbacks must be thread-safe; no claim of CPU acceleration for Python-bound work. JSON checkpoints save RNG and population; change the problem revision if callback semantics change. Resume trusts checkpoint data; do not use untrusted checkpoints for scientific claims.

## Advanced algorithms

`nsga3` implements reference-direction niching with ideal/extreme-point normalization and a nadir fallback. `moead` is a constrained generational decomposition variant with Tchebycheff scalarization and neighborhood replacement; its ideal point is recomputed per generation rather than maintained as an unbounded historical state. `surrogate` uses a local Gaussian-process-style RBF regression over the current population with randomized scalarization, lower confidence bounds, and a distance penalty for batch diversity. It is an approximate fixed-kernel surrogate-assisted method, not full hyperparameter-trained Bayesian optimization or EHVI. All methods use the same evaluation accounting and checkpoint contract. Reference directions use a deterministic simplex lattice with a capped enumeration and a deterministic Dirichlet fallback for high dimensions.

## Simulator integration

The public simulator adapter accepts a trusted deterministic mapping-returning callable and evaluates objectives and constraint residuals in one simulation call. It supports explicit ordered metric names, mixed objective directions and a caller-supplied revision. It is a reusable bridge for other Aether scientific packages, not a claim that those repositories have been modified.

    nido --problem rc --algorithm nsga2
    nido --problem cantilever --algorithm nsga3

The RC and cantilever examples use closed-form idealized equations in SI units, not validated finite-element, fabrication, or certification workflows. See docs/integration.md for the callback contract.

## Accelerated evolutionary candidate

All two-objective evolutionary algorithms now use an exact Fenwick maximum-rank sweep: identical objectives receive identical ranks, and infeasible groups follow all feasible fronts in increasing violation order. The original quadratic implementation is retained as a differential-test oracle and remains the many-objective fallback. The optional nsga2-fast strategy adds vectorized SBX and mutation, and direct-domination/crowding tournaments with shuffled pairing. It has different RNG consumption and is not assumed to be a quality improvement until benchmarked; nsga2 retains the original mating semantics. Both native variants are included in the unchanged-budget pymoo comparison.

## Historical Pareto archive

Set Config(archive=True) or pass --archive to retain the exact constraint-nondominated set of distinct evaluated designs, including candidates discarded by population selection. Two-objective filtering uses sorted sweeps; higher-dimensional filtering uses bounded-memory pairwise comparisons. The archive is checkpointed and restored. It is intentionally not size-capped and can grow with the evaluation budget. By default the returned front remains population-only.

## Sequential Bayesian optimization

    from nido import BayesianConfig, bayesian_optimize
    from nido.problems import zdt1
    r = bayesian_optimize(zdt1(4), BayesianConfig(budget=40, initial=12),
                          reference=[1.1, 10.1])

Native independent Gaussian processes fit RBF length scales and noise levels by finite-grid marginal likelihood maximization. Exact two-objective expected hypervolume improvement (EHVI) scores a finite candidate pool. It is sequential and supports mixed objective directions via transformation. Constraints are handled by a Gaussian process over the maximum signed residual, with feasibility-weighted improvement and a separate feasibility discovery phase. Many-objective problems default to ParEGO-style random augmented Tchebycheff scalarization and scalar expected improvement. The reference point is in original objective directions and must be fixed in advance. This is not joint qEHVI or exact many-objective EHVI; the feasibility model and random scalarization are approximations. GP training uses at most the configured number of distinct evaluated designs, while the acquisition front uses all observations. Bayesian runs support atomic JSON checkpoints and exact-budget continuation using checkpoint=path and resume=True. Run python benchmarks/bayesian.py for the matched-budget Bayesian versus evolutionary and random comparison; every method returns the historical nondominated front.

## External baseline

    python -m pip install -e '.[compare]'
    python benchmarks/external.py > external.json

A pinned pymoo 0.6.1.5 baseline (NumPy 1.26.4 and SciPy 1.13.1 in the comparison environment only, to avoid the removed NumPy row_stack API) runs against native NSGA-II on identical ZDT1/ZDT2 objectives, equal population and exact counted evaluation budgets, identical seed values (not identical RNG streams), and final feasible population fronts. The external baseline uses its own implementation and configured operator settings. Results are descriptive, not a superiority gate.

## Evidence

    python benchmarks/run.py --seeds 5 > benchmark.json

This compares equal evaluation budgets on ZDT1/ZDT2/DTLZ2 and reports per-seed runtime, 2D HV and IGD. DTLZ2 uses a seeded unit-sphere reference sample and reports IGD only. Use python benchmarks/summarize.py benchmark.json for a grouped summary. No claim of superiority or global optimality. DTLZ2, shifted Rastrigin/sphere, and a toy truss model are included. The engineering example is not validated for real-world structural design.

## Expanded scientific workstation (1.0 release candidate)

    nido-workstation --port 8765 --registry runs/workstation.json

Open http://127.0.0.1:8765 locally. Select a built-in model or define a restricted numeric JSON mathematical problem; compare runs, monitor evaluation progress/convergence, export JSON, and recover the last 12 experiments across restarts. No remote hosting, arbitrary code execution, or cloud requirement.

### Expanded Python APIs

- ScalarConfig / scalar_optimize: bounded CMA-ES, PSO, JADE/SHADE/L-SHADE-style solvers.
- external_optimize: optional MO-CMA-ES (DEAP), SMS-EMOA/RVEA (pymoo), pagmo NSGA-II. Unconstrained, exact counted budgets.
- BayesianConfig acquisition='mc-ehvi': truncated Monte Carlo integration of independent-normal attainment probability for many objectives. ParEGO remains the default.
- PortfolioConfig / optimize_portfolio / auto_optimize: budget-aware routing, UCB adaptive operator selection and a shared-history GP arm.
- Variable / MixedProblem / optimize_mixed: real, integer, binary, categorical variables; equality residuals; robust_problem for finite scenario sets.
- PermutationProblem / optimize_permutation: permutation-native crossover and mutation.
- latin_hypercube, sensitivity, identify, multifidelity, cross_validate_gp, active_learning, predictive_uncertainty: experiment design, calibration and surrogate workflows.
- nido.ecosystem: actual pinned API adapters for six scientific packages and AetherGrid approved grid search. Install each upstream in a compatible environment; see ecosystem-lock.json.

### Optional acceleration and qualification

    python scripts/build_native.py
    python -m pip install -e '.[advanced]'
    python benchmarks/broad.py > broad.json
    python benchmarks/broad_summary.py broad.json

The optional C++ rank library is built locally on Linux, macOS or Windows and used for many-objective sorting. It uses explicit SSE2 comparisons on x86-64 and a scalar fallback on other architectures. Set NIDO_NATIVE_THREADS=4 to enable bounded parallel predecessor construction; single-threaded linear-space ranking remains the default. The native rank benchmark records timings for all variants. CuPy batch bridge requires caller-provided GPU hardware and simulator. Use a separate environment for the bbob extra (NumPy 2.2.6) and botorch extra. No universal speed or quality dominance is claimed. See docs/CAMPAIGNS_K_R.md for 40 gates and explicit limitations.

## Remaining research directions

- Expanded many-objective benchmarks, baseline comparisons and tuned acquisition policies.
- Validated domain adapters and multi-fidelity evaluation.
- Scalable sorting, external-library differential testing, and performance qualification.
- Persistent external Pareto archive, experiment registry, and richer constraint scaling.

Version 1.0rc1 is a release candidate, not an industrial certification. Promotion requires fresh CI evidence.

## License and release

Apache-2.0. The optional third-party packages are installed separately and retain their own licenses. The release workflow can be manually dispatched on main or automatically triggered after successful qualification of an explicit main commit whose subject begins with 'Publish AetherNIDO v'. Both routes require the exact current main SHA and all 23 qualification jobs to pass; they publish a wheel, source distribution and SHA-256 checksums as a version-matched GitHub release. The current version is a prerelease.
