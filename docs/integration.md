# Scientific simulator integration

AetherNIDO is a library, not a mandatory application runtime. Existing physics, circuit, optics or materials applications can call optimize with a Problem or expose a deterministic scalar mapping through simulator_problem.

Example (idealized loss tradeoff):

    from nido import simulator_problem, optimize, Config

    def simulate(x):
        return {"loss": x[0]**2,
                "cost": (1-x[0])**2,
                "capacity_residual": 0.1-x[0]}

    p = simulator_problem("example", [0.0], [1.0], simulate,
                          ["loss", "cost"], ["capacity_residual"],
                          revision="example-v1")
    result = optimize(p, Config(population=64, generations=100))

## Contract

- Bounds use physical units; operators use normalized internal coordinates.
- Objective and constraint names identify scalar outputs; directions +1/-1 indicate minimize/maximize.
- Constraint residuals <= 0 are feasible. Use dimensionless residuals of comparable scale.
- The optimizer calls the simulator once per candidate, even with multiple objectives and constraints.
- Threaded mode requires deterministic thread-safe callbacks.
- Non-finite values and callback exceptions fail the run rather than masquerading as valid evaluations.
- Change revision whenever the underlying simulator, discretization or metric semantics change.
- Checkpoints are local JSON data, not a sandbox or proof of simulator correctness.

For external solvers, implement an adapter in the calling application that manages solver lifecycle and resource limits. NIDO itself does not execute shell strings, discover external code, or validate physical fidelity. The example RC and beam problems are analytic educational examples only.

## Scope of current integration

This contract supports Python-callable integrations. No API in another Aether repository was assumed or changed. Real cross-repository adapters require inspection and versioned tests against those packages.
