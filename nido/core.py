"""Native bounded continuous multiobjective optimization.

Every objective is internally minimized. Constraint callbacks return g(x) <= 0.
Callbacks must be deterministic and thread-safe when workers > 1.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import json
import os
import tempfile
import numpy as np

Array = np.ndarray

@dataclass(frozen=True)
class Problem:
    name: str
    lower: Array
    upper: Array
    objective: Callable[[Array], Array]
    n_objectives: int
    constraints: Callable[[Array], Array] | None = None
    directions: tuple[int, ...] = ()
    # Change revision whenever callback semantics change; part of checkpoint identity.
    revision: str = "1"
    joint: Callable[[Array], tuple[Array, Array]] | None = None
    batch: Callable[[Array], tuple[Array, Array]] | None = None

    def __post_init__(self):
        lo, hi = np.array(self.lower, float, copy=True), np.array(self.upper, float, copy=True)
        if lo.ndim != 1 or lo.size == 0 or lo.shape != hi.shape:
            raise ValueError("invalid bounds shape")
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.all(lo < hi)
                and np.isfinite(hi - lo).all()):
            raise ValueError("bounds must be finite and strictly ordered")
        if self.n_objectives < 2:
            raise ValueError("at least two objectives required")
        d = tuple(self.directions) or (1,) * self.n_objectives
        if len(d) != self.n_objectives or any(i not in (-1, 1) for i in d):
            raise ValueError("directions: +1 minimize, -1 maximize")
        lo.setflags(write=False)
        hi.setflags(write=False)
        object.__setattr__(self, "lower", lo)
        object.__setattr__(self, "upper", hi)
        object.__setattr__(self, "directions", d)

@dataclass(frozen=True)
class Config:
    population: int = 100
    generations: int = 100
    seed: int = 42
    algorithm: str = "nsga2"
    crossover: float = .9
    mutation: float | None = None
    eta_c: float = 15.
    eta_m: float = 20.
    differential_weight: float = .5
    workers: int = 1
    archive: bool = False

    def __post_init__(self):
        if self.population < 4 or self.generations < 0 or self.workers < 1:
            raise ValueError("invalid population, generations or workers")
        if self.algorithm not in ("nsga2", "nsga2-fast", "de", "random", "nsga3", "moead", "surrogate"):
            raise ValueError("unknown algorithm")
        for p in (self.crossover, self.mutation):
            if p is not None and not 0 <= p <= 1:
                raise ValueError("invalid probability")
        if not (np.isfinite(self.eta_c) and np.isfinite(self.eta_m)
                and self.eta_c > 0 and self.eta_m > 0
                and 0 < self.differential_weight <= 2):
            raise ValueError("invalid operator parameters")

@dataclass
class Result:
    x: Array
    f: Array
    violation: Array
    evaluations: int
    generation: int

    @property
    def feasible(self):
        return self.violation == 0

def evaluate(problem, x, workers=1, *, return_margin=False):
    def one(row):
        if problem.joint is not None:
            raw_f, raw_g = problem.joint(row.copy())
        else:
            raw_f = problem.objective(row.copy())
            raw_g = problem.constraints(row.copy()) if problem.constraints else []
        f = np.asarray(raw_f, float)
        if f.shape != (problem.n_objectives,) or not np.isfinite(f).all():
            raise ValueError("objective must return finite vector of declared length")
        g = np.asarray(raw_g, float)
        if g.ndim != 1 or not np.isfinite(g).all():
            raise ValueError("constraints must return finite vector")
        cv = float(np.maximum(g, 0).sum())
        if not np.isfinite(cv):
            raise ValueError("constraint violation overflow")
        return f * problem.directions, cv, float(g.max()) if len(g) else -1.
    if problem.batch is not None:
        if workers != 1:
            raise ValueError('batch callbacks own their parallelism; workers must be 1')
        f,g = (np.asarray(a,float) for a in problem.batch(np.array(x,copy=True)))
        if f.shape != (len(x),problem.n_objectives) or g.ndim != 2 or g.shape[0] != len(x) or not np.isfinite(f).all() or not np.isfinite(g).all():
            raise ValueError('invalid batch objective or constraint arrays')
        cv = np.maximum(g,0).sum(axis=1)
        if not np.isfinite(cv).all():
            raise ValueError('constraint violation overflow')
        margin = g.max(axis=1) if g.shape[1] else np.full(len(x),-1.)
        result = (f*problem.directions,cv)
        return (*result,margin) if return_margin else result
    if workers == 1:
        records = list(map(one, x))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            records = list(pool.map(one, x))
    result = (np.stack([r[0] for r in records]), np.array([r[1] for r in records]))
    return (*result, np.array([r[2] for r in records])) if return_margin else result

def _quadratic_ranks(f, cv):
    """Reference Deb constraint dominance, O(N^2 M) time and O(N^2) memory."""
    n = len(f)
    dom = np.zeros((n, n), dtype=bool)
    for i in range(n):
        less = cv[i] < cv
        equal_feasible = (cv[i] == 0) & (cv == 0)
        dom[i] = less | (equal_feasible & np.all(f[i] <= f, axis=1)
                         & np.any(f[i] < f, axis=1))
    count = dom.sum(axis=0).astype(int)
    rank = np.full(n, -1, dtype=int)
    fronts = []
    current = np.flatnonzero(count == 0)
    while current.size:
        rank[current] = len(fronts)
        fronts.append(current)
        count[current] = -1
        count -= dom[current].sum(axis=0)
        current = np.flatnonzero(count == 0)
    if np.any(rank < 0):
        raise RuntimeError("dominance cycle")
    return rank, fronts

def ranks_and_fronts(f, cv):
    """Exact 2D rank sweep in O(N log N) time, O(N) space; quadratic fallback."""
    if f.shape[1] != 2 or not len(f):
        from .native import native_ranks
        result = native_ranks(f, cv)
        return result if result is not None else _quadratic_ranks(f, cv)
    from .fast import ranks_2d
    return ranks_2d(f, cv)

def crowding(f, idx):
    """Distances indexed locally within exactly the supplied front."""
    values = f[idx]
    n = len(idx)
    distance = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for col in values.T:
        order = np.argsort(col, kind="stable")
        scale = np.max(np.abs(col))
        if scale == 0:
            continue
        normalized = col / scale
        span = normalized[order[-1]] - normalized[order[0]]
        if span == 0:
            continue
        distance[order[[0, -1]]] = np.inf
        distance[order[1:-1]] += (normalized[order[2:]] - normalized[order[:-2]]) / span
    return distance

def survival(x, f, cv, size):
    _, fronts = ranks_and_fronts(f, cv)
    selected = []
    for idx in fronts:
        remaining = size - len(selected)
        if len(idx) <= remaining:
            selected.extend(idx.tolist())
        else:
            order = np.argsort(-crowding(f, idx), kind="stable")
            selected.extend(idx[order[:remaining]].tolist())
        if len(selected) == size:
            break
    return x[selected], f[selected], cv[selected]

def sbx(a, b, cfg, rng):
    c, d = a.copy(), b.copy()
    if rng.random() >= cfg.crossover:
        return c, d
    for j in range(len(a)):
        if rng.random() > .5 or abs(a[j] - b[j]) <= 1e-14:
            continue
        y1, y2 = sorted((a[j], b[j]))
        delta = y2 - y1
        u = rng.random()
        def beta(bound):
            alpha = 2 - bound ** -(cfg.eta_c + 1)
            return (u * alpha if u <= 1 / alpha else 1 / (2 - u * alpha)) ** (1 / (cfg.eta_c + 1))
        v1 = .5 * (y1 + y2 - beta(1 + 2 * y1 / delta) * delta)
        v2 = .5 * (y1 + y2 + beta(1 + 2 * (1 - y2) / delta) * delta)
        c[j], d[j] = (v1, v2) if rng.random() < .5 else (v2, v1)
    return np.clip(c, 0, 1), np.clip(d, 0, 1)

def mutate(x, cfg, rng):
    y = x.copy()
    p = cfg.mutation if cfg.mutation is not None else 1 / len(y)
    power = 1 / (cfg.eta_m + 1)
    for j in range(len(y)):
        if rng.random() >= p:
            continue
        u = rng.random()
        v = y[j]
        if u < .5:
            delta = (2*u + (1-2*u)*(1-v)**(cfg.eta_m+1))**power - 1
        else:
            delta = 1 - (2*(1-u)+2*(u-.5)*v**(cfg.eta_m+1))**power
        y[j] = v + delta
    return np.clip(y, 0, 1)

def offspring(x, f, cv, cfg, rng):
    n, dim = x.shape
    if cfg.algorithm == "random":
        return rng.random(x.shape)
    if cfg.algorithm == "nsga2-fast":
        from .fast import batched_offspring
        return batched_offspring(x, f, cv, cfg, rng)
    if cfg.algorithm == "surrogate":
        from .advanced import surrogate_candidates
        return surrogate_candidates(x, f, cv, rng)
    if cfg.algorithm == "de":
        children = []
        for i in range(n):
            a, b, c = rng.choice(np.delete(np.arange(n), i), 3, replace=False)
            donor = np.clip(x[a] + cfg.differential_weight * (x[b] - x[c]), 0, 1)
            mask = rng.random(dim) < cfg.crossover
            mask[rng.integers(dim)] = True
            children.append(np.where(mask, donor, x[i]))
        return np.stack(children)
    rank, fronts = ranks_and_fronts(f, cv)
    dist = np.zeros(n)
    for idx in fronts:
        dist[idx] = crowding(f, idx)
    def parent():
        a, b = rng.integers(n, size=2)
        if cfg.algorithm == "nsga3":
            return x[a] if cv[a] < cv[b] else x[b] if cv[b] < cv[a] else x[a if rng.random() < .5 else b]
        return x[a] if (rank[a], -dist[a]) < (rank[b], -dist[b]) else x[b]
    children = []
    while len(children) < n:
        a, b = sbx(parent(), parent(), cfg, rng)
        children.extend((mutate(a, cfg, rng), mutate(b, cfg, rng)))
    return np.stack(children[:n])

def _identity(p, cfg):
    from dataclasses import asdict
    settings = asdict(cfg)
    settings.pop("generations")
    settings.pop("workers")
    if not settings["archive"]:
        settings.pop("archive")
    return dict(name=p.name, revision=p.revision, lower=p.lower.tolist(),
                upper=p.upper.tolist(), directions=list(p.directions), config=settings)

def _save(path, identity, gen, x, f, cv, rng, archive=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(schema=1, identity=identity, generation=gen, x=x.tolist(),
                f=f.tolist(), cv=cv.tolist(), rng=rng.bit_generator.state)
    if archive is not None:
        data["archive"] = [a.tolist() for a in archive]
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".nido-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(data, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def optimize(problem: Problem, cfg: Config = Config(), *, checkpoint=None, resume=False, observer=None):
    """Budget = population * (generations + 1); return best constraint-nondominated front.

    Checkpoints store normalized population, internal minimization values and RNG.
    Resume requires the same problem revision and search configuration.
    """
    rng = np.random.default_rng(cfg.seed)
    identity = _identity(problem, cfg)
    width = problem.upper - problem.lower
    from .archive import ParetoArchive
    archive = ParetoArchive() if cfg.archive else None
    def assess(z):
        ff, vv = evaluate(problem, problem.lower + z * width, cfg.workers)
        if archive is not None:
            archive.add(z, ff, vv)
        return ff, vv
    if resume:
        if checkpoint is None:
            raise ValueError("resume requires checkpoint")
        data = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        if data.get("schema") != 1 or data.get("identity") != identity:
            raise ValueError("checkpoint identity mismatch")
        gen = data["generation"]
        x, f, cv = (np.asarray(data[k], float) for k in ("x", "f", "cv"))
        if (type(gen) is not int or not 0 <= gen <= cfg.generations
            or x.shape != (cfg.population, len(width))
            or f.shape != (cfg.population, problem.n_objectives)
            or cv.shape != (cfg.population,)
            or not all(np.isfinite(a).all() for a in (x, f, cv))
            or np.any((x < 0) | (x > 1)) or np.any(cv < 0)):
            raise ValueError("invalid checkpoint")
        if archive is not None:
            try:
                ax, af, av = (np.asarray(a,float) for a in data["archive"])
                if (ax.ndim != 2 or ax.shape[1] != len(width) or not len(ax)
                    or af.shape != (len(ax),problem.n_objectives)
                    or av.shape != (len(ax),)
                    or len(ax)>cfg.population*(gen+1)
                    or not all(np.isfinite(a).all() for a in (ax,af,av))
                    or np.any((ax<0)|(ax>1)) or np.any(av<0)):
                    raise ValueError("invalid archive")
                archive.add(ax,af,av)
                if len(archive.data[0]) != len(ax):
                    raise ValueError("checkpoint archive is not nondominated")
            except (KeyError, TypeError) as exc:
                raise ValueError("missing checkpoint archive") from exc
        rng.bit_generator.state = data["rng"]
    else:
        gen = 0
        x = rng.random((cfg.population, len(width)))
        f, cv = assess(x)
        if checkpoint is not None:
            _save(checkpoint, identity, gen, x, f, cv, rng, archive.data if archive is not None else None)
    def observe():
        if observer is not None:
            observer(dict(generation=gen,evaluations=cfg.population*(gen+1),feasible=int(np.sum(cv==0)),
                          best_violation=float(np.min(cv)),diversity=float(np.mean(np.std(x,axis=0))),
                          best_objectives=(np.min(f[cv==0],axis=0)*problem.directions).tolist() if np.any(cv==0) else None))
    observe()
    if cfg.algorithm in ("nsga3", "moead"):
        from .advanced import reference_directions, nsga3_survival, moead_step
        directions = reference_directions(problem.n_objectives, cfg.population)
    for gen in range(gen + 1, cfg.generations + 1):
        if cfg.algorithm == "moead":
            x, f, cv = moead_step(x, f, cv, directions, cfg, rng, assess)
        else:
            y = offspring(x, f, cv, cfg, rng)
            fy, cy = assess(y)
            combined = (np.concatenate((x, y)), np.concatenate((f, fy)),
                        np.concatenate((cv, cy)))
            if cfg.algorithm == "nsga3":
                x, f, cv = nsga3_survival(*combined, cfg.population, directions, rng)
            else:
                x, f, cv = survival(*combined, cfg.population)
        if checkpoint is not None:
            _save(checkpoint, identity, gen, x, f, cv, rng, archive.data if archive is not None else None)
        observe()
    if archive is not None:
        x, f, cv = archive.data
        idx = np.arange(len(x))
    else:
        _, fronts = ranks_and_fronts(f, cv)
        idx = fronts[0]
    return Result(problem.lower + x[idx] * width, f[idx] * problem.directions,
                  cv[idx], cfg.population * (gen + 1), gen)
