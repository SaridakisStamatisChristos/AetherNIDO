# Enhanced NIDO with additional safe simulators and improved algorithms

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List, Callable, Dict, Any, Tuple
import random
import math
import json
import os
import pickle
import numpy as np
from abc import ABC, abstractmethod

Vector = list[float]

# ============================== Enhanced Config ======================================

@dataclass
class RunConfig:
    seed: int = 42
    dim: int = 8
    pop_size: int = 128
    generations: int = 80
    bounds_low: float = 0.0
    bounds_high: float = 1.0
    mutation_prob: float = 0.2
    mutation_sigma: float = 0.08
    crossover_eta: float = 15.0
    diversity_k: int = 50
    log_path: str = "runs/nido_log.jsonl"
    checkpoint_path: Optional[str] = "runs/nido_ckpt.pkl"
    # New parameters
    crowding_distance_weight: float = 0.1
    constraint_penalty: float = 1000.0
    adaptive_mutation: bool = True
    elitism_ratio: float = 0.1

# ============================== Enhanced Objectives ===================================

@dataclass
class Objective:
    name: str
    fn: Callable[[Vector], float]
    minimize: bool = True
    weight: float = 1.0  # For weighted objectives if needed

@dataclass
class Constraint:
    name: str
    fn: Callable[[Vector], bool]
    penalty: float = 1000.0  # Penalty for constraint violation

@dataclass
class Problem:
    objectives: List[Objective]
    constraints: List[Constraint]
    bounds: Tuple[Vector, Vector]
    name: str = "Generic Problem"

# ============================== Enhanced Storage ===================================

def ensure_dir(path: str):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

class Logger:
    def __init__(self, path: str):
        self.path = path
        ensure_dir(path)
        if not os.path.exists(path):
            open(path, 'w').close()
    
    def log(self, record: dict):
        with open(self.path, 'a') as f:
            f.write(json.dumps(record) + "\n")
    
    def checkpoint(self, path: str, obj: Any):
        ensure_dir(path)
        with open(path, 'wb') as f:
            pickle.dump(obj, f)
    
    def load_ckpt(self, path: str):
        with open(path, 'rb') as f:
            return pickle.load(f)

# ============================== Safe Simulator Interface ===========================

class SafeSimulator(ABC):
    """Abstract base class for all safe simulators"""
    
    @abstractmethod
    def evaluate(self, x: Vector) -> Dict[str, float]:
        """Evaluate objectives for design vector x"""
        pass
    
    @abstractmethod
    def feasible(self, x: Vector) -> bool:
        """Check if design vector x satisfies all constraints"""
        pass
    
    @property
    @abstractmethod
    def safety_domain(self) -> str:
        """Return the safety domain this simulator operates in"""
        pass

# ============================== Enhanced Safe Simulators ===========================

class ToyMathSimulator(SafeSimulator):
    """Enhanced toy mathematical functions for testing"""
    
    def __init__(self, dim: int, function_type: str = "rastrigin_sphere"):
        self.dim = dim
        self.function_type = function_type
    
    @property
    def safety_domain(self) -> str:
        return "Pure Mathematics - Benchmark Functions"
    
    def evaluate(self, x: Vector) -> Dict[str, float]:
        if self.function_type == "rastrigin_sphere":
            return self._rastrigin_sphere(x)
        elif self.function_type == "zdt1":
            return self._zdt1(x)
        elif self.function_type == "schaffer":
            return self._schaffer(x)
        else:
            raise ValueError(f"Unknown function type: {self.function_type}")
    
    def _rastrigin_sphere(self, x: Vector) -> Dict[str, float]:
        A = 10.0
        # Rastrigin (shifted to make optimization non-trivial)
        f1 = A * self.dim + sum((xi - 0.5)**2 - A * math.cos(2 * math.pi * (xi - 0.5)) for xi in x)
        # Sphere (shifted)
        f2 = sum((xi - 0.2)**2 for xi in x)
        return {"f1": f1, "f2": f2}
    
    def _zdt1(self, x: Vector) -> Dict[str, float]:
        """ZDT1 test function - classic multi-objective benchmark"""
        f1 = x[0]
        g = 1 + 9 * sum(x[1:]) / (len(x) - 1)
        h = 1 - math.sqrt(f1 / g)
        f2 = g * h
        return {"f1": f1, "f2": f2}
    
    def _schaffer(self, x: Vector) -> Dict[str, float]:
        """Schaffer function N.1"""
        x1, x2 = x[0], x[1] if len(x) > 1 else x[0]
        f1 = x1**2
        f2 = (x1 - 2)**2
        return {"f1": f1, "f2": f2}
    
    def feasible(self, x: Vector) -> bool:
        # Simple box constraints plus sum constraint
        return (all(0 <= xi <= 1 for xi in x) and 
                sum(x) <= self.dim * 0.7)

class MechanicalTrussSimulator(SafeSimulator):
    """Safe mechanical truss optimization (toy model)"""
    
    def __init__(self, dim: int):
        self.dim = dim
        assert dim >= 4, "Need at least 4 dimensions for truss"
    
    @property
    def safety_domain(self) -> str:
        return "Mechanical Engineering - Simplified Truss Analysis"
    
    def evaluate(self, x: Vector) -> Dict[str, float]:
        # x represents cross-sectional areas of truss members
        # This is a toy model - NOT for real structural analysis
        
        # Objective 1: Minimize weight (sum of areas)
        weight = sum(x)
        
        # Objective 2: Minimize deflection (simplified model)
        # Using arbitrary coefficients for demonstration
        stiffness = sum(xi**2 for xi in x)
        deflection = 100.0 / (stiffness + 1e-6)  # Prevent division by zero
        
        return {"weight": weight, "deflection": deflection}
    
    def feasible(self, x: Vector) -> bool:
        # Minimum area constraints (prevent zero cross-sections)
        min_area = 0.01
        # Maximum area constraints (material availability)
        max_area = 1.0
        return all(min_area <= xi <= max_area for xi in x)

class RFAntennaSimulator(SafeSimulator):
    """Safe RF antenna shape optimization (surrogate model)"""
    
    def __init__(self, dim: int):
        self.dim = dim
        self.target_freq = 2.4  # GHz (WiFi band - safe frequency)
    
    @property
    def safety_domain(self) -> str:
        return "RF Engineering - Antenna Surrogate Model (WiFi Band Only)"
    
    def evaluate(self, x: Vector) -> Dict[str, float]:
        # x represents antenna geometry parameters (normalized)
        # This is a surrogate model, NOT real electromagnetic simulation
        
        # Objective 1: Frequency error from target
        # Simple polynomial surrogate
        freq_response = 2.0 + sum((i+1) * xi * math.sin(math.pi * xi) for i, xi in enumerate(x))
        freq_error = abs(freq_response - self.target_freq)
        
        # Objective 2: Size penalty (prefer compact antennas)
        size_penalty = sum(xi**2 for xi in x)
        
        return {"freq_error": freq_error, "size": size_penalty}
    
    def feasible(self, x: Vector) -> bool:
        # Physical realizability constraints
        return (all(0.1 <= xi <= 0.9 for xi in x) and
                sum(x) >= 0.5)  # Minimum total antenna size

# ============================== Enhanced NIDO Core ==================================

def dominates(a: List[float], b: List[float]) -> bool:
    return all(va <= vb for va, vb in zip(a, b)) and any(va < vb for va, vb in zip(a, b))

def pareto_front(objs: List[List[float]]) -> List[int]:
    n = len(objs)
    is_dominated = [False] * n
    for i in range(n):
        if is_dominated[i]:
            continue
        for j in range(n):
            if i == j:
                continue
            if dominates(objs[j], objs[i]):
                is_dominated[i] = True
                break
    return [i for i, d in enumerate(is_dominated) if not d]

def crowding_distance(objs: List[List[float]], indices: List[int]) -> List[float]:
    """Calculate crowding distance for diversity preservation"""
    if len(indices) <= 2:
        return [float('inf')] * len(indices)
    
    n_obj = len(objs[0])
    distances = [0.0] * len(indices)
    
    for m in range(n_obj):
        # Sort by objective m
        sorted_indices = sorted(range(len(indices)), key=lambda i: objs[indices[i]][m])
        
        # Boundary points get infinite distance
        distances[sorted_indices[0]] = float('inf')
        distances[sorted_indices[-1]] = float('inf')
        
        # Calculate distances for interior points
        obj_min = objs[indices[sorted_indices[0]]][m]
        obj_max = objs[indices[sorted_indices[-1]]][m]
        
        if obj_max - obj_min > 1e-10:  # Avoid division by zero
            for i in range(1, len(sorted_indices) - 1):
                idx = sorted_indices[i]
                prev_obj = objs[indices[sorted_indices[i-1]]][m]
                next_obj = objs[indices[sorted_indices[i+1]]][m]
                distances[idx] += (next_obj - prev_obj) / (obj_max - obj_min)
    
    return distances

def clip(x: Vector, low: Vector, high: Vector) -> Vector:
    return [max(l, min(h, xi)) for xi, l, h in zip(x, low, high)]

def polynomial_mutation(x: Vector, eta: float, prob: float, low: Vector, high: Vector) -> Vector:
    """Polynomial mutation operator (more efficient than Gaussian)"""
    y = x[:]
    for i in range(len(y)):
        if random.random() < prob:
            xi = y[i]
            li, hi = low[i], high[i]
            delta = min(xi - li, hi - xi) / (hi - li)
            
            u = random.random()
            if u <= 0.5:
                bl = 2 * u + (1 - 2 * u) * (1 - delta)**(eta + 1)
                b = bl**(1.0 / (eta + 1)) - 1.0
            else:
                bu = 2 * (1 - u) + 2 * (u - 0.5) * (1 - delta)**(eta + 1)
                b = 1.0 - bu**(1.0 / (eta + 1))
            
            y[i] = xi + b * (hi - li)
    
    return clip(y, low, high)

def sbx_crossover(p1: Vector, p2: Vector, eta: float, low: Vector, high: Vector) -> Tuple[Vector, Vector]:
    """Simulated Binary Crossover (SBX)"""
    c1, c2 = p1[:], p2[:]
    
    for i in range(len(p1)):
        if random.random() <= 0.5:
            y1, y2 = p1[i], p2[i]
            li, hi = low[i], high[i]
            
            if abs(y1 - y2) > 1e-14:
                if y1 > y2:
                    y1, y2 = y2, y1
                
                beta = 1.0 + 2.0 * min(y1 - li, hi - y2) / (y2 - y1)
                alpha = 2.0 - beta**-(eta + 1)
                
                u = random.random()
                if u <= 1.0 / alpha:
                    betaq = (u * alpha)**(1.0 / (eta + 1))
                else:
                    betaq = (1.0 / (2.0 - u * alpha))**(1.0 / (eta + 1))
                
                c1[i] = 0.5 * ((y1 + y2) - betaq * (y2 - y1))
                c2[i] = 0.5 * ((y1 + y2) + betaq * (y2 - y1))
    
    return clip(c1, low, high), clip(c2, low, high)

def tournament_selection(pop: List[Vector], metrics: List[List[float]], 
                        feas: List[bool], k: int = 3) -> Vector:
    """Tournament selection with constraint handling"""
    candidates = random.sample(range(len(pop)), min(k, len(pop)))
    
    # Prefer feasible solutions
    feasible_candidates = [i for i in candidates if feas[i]]
    if feasible_candidates:
        candidates = feasible_candidates
    
    # Select best by Pareto dominance or random if non-dominated
    best = candidates[0]
    for candidate in candidates[1:]:
        if dominates(metrics[candidate], metrics[best]):
            best = candidate
    
    return pop[best]

def evolve(problem: Problem, cfg: RunConfig, logger: Logger, simulator: SafeSimulator):
    """Enhanced NSGA-II inspired evolutionary algorithm"""
    random.seed(cfg.seed)
    low, high = problem.bounds
    
    def random_individual():
        return [random.uniform(l, h) for l, h in zip(low, high)]
    
    # Initialize population
    pop: List[Vector] = [random_individual() for _ in range(cfg.pop_size)]
    
    def evaluate_population(P: List[Vector]):
        metrics = []
        feas = []
        for x in P:
            try:
                m = simulator.evaluate(x)
                obj_values = []
                for obj in problem.objectives:
                    val = m[obj.name]
                    if not obj.minimize:
                        val = -val  # Convert maximization to minimization
                    obj_values.append(val)
                metrics.append(obj_values)
                
                # Check constraints
                feasible = simulator.feasible(x) and all(c.fn(x) for c in problem.constraints)
                feas.append(feasible)
                
            except Exception as e:
                logger.log({"error": f"Evaluation failed: {str(e)}", "individual": x})
                # Assign worst possible values
                metrics.append([float('inf')] * len(problem.objectives))
                feas.append(False)
        
        return metrics, feas
    
    metrics, feas = evaluate_population(pop)
    
    # Evolution loop
    for gen in range(cfg.generations):
        # Log current generation statistics
        feasible_count = sum(feas)
        if feasible_count > 0:
            front_idx = pareto_front([metrics[i] for i in range(len(metrics)) if feas[i]])
            if front_idx:
                # Adjust indices to original population
                feasible_indices = [i for i, f in enumerate(feas) if f]
                actual_front_idx = [feasible_indices[i] for i in front_idx]
                best = min(actual_front_idx, key=lambda i: sum(metrics[i]))
                
                logger.log({
                    "generation": gen,
                    "feasible_count": feasible_count,
                    "front_size": len(front_idx),
                    "best_objectives": metrics[best],
                    "best_individual": pop[best],
                    "hypervolume_proxy": -sum(metrics[best])  # Simple proxy
                })
        
        # Generate offspring
        offspring: List[Vector] = []
        while len(offspring) < cfg.pop_size:
            # Selection
            p1 = tournament_selection(pop, metrics, feas)
            p2 = tournament_selection(pop, metrics, feas)
            
            # Crossover
            if random.random() < 0.9:  # Crossover probability
                c1, c2 = sbx_crossover(p1, p2, cfg.crossover_eta, low, high)
            else:
                c1, c2 = p1[:], p2[:]
            
            # Mutation
            mutation_rate = cfg.mutation_prob
            if cfg.adaptive_mutation and gen > 10:
                # Adapt mutation rate based on diversity
                avg_fitness = sum(sum(m) for m in metrics) / len(metrics) if metrics else 1.0
                if avg_fitness < 0.1:  # Low diversity
                    mutation_rate *= 1.5
            
            c1 = polynomial_mutation(c1, 20.0, mutation_rate, low, high)
            c2 = polynomial_mutation(c2, 20.0, mutation_rate, low, high)
            
            offspring.extend([c1, c2])
        
        offspring = offspring[:cfg.pop_size]
        
        # Evaluate offspring
        off_metrics, off_feas = evaluate_population(offspring)
        
        # Environmental selection (NSGA-II style)
        combined = pop + offspring
        combined_metrics = metrics + off_metrics
        combined_feas = feas + off_feas
        
        # Separate feasible and infeasible solutions
        feasible_idx = [i for i, ok in enumerate(combined_feas) if ok]
        infeasible_idx = [i for i, ok in enumerate(combined_feas) if not ok]
        
        new_pop_idx = []
        
        # First, select from feasible solutions
        if feasible_idx:
            feasible_objs = [combined_metrics[i] for i in feasible_idx]
            fronts = []
            remaining = list(range(len(feasible_idx)))
            
            while remaining and len(new_pop_idx) < cfg.pop_size:
                front_rel = pareto_front([feasible_objs[i] for i in remaining])
                front_abs = [feasible_idx[remaining[i]] for i in front_rel]
                
                if len(new_pop_idx) + len(front_abs) <= cfg.pop_size:
                    new_pop_idx.extend(front_abs)
                    remaining = [i for i in remaining if i not in front_rel]
                else:
                    # Need to select subset based on crowding distance
                    crowding_dist = crowding_distance(feasible_objs, front_rel)
                    sorted_by_crowding = sorted(enumerate(front_rel), 
                                              key=lambda x: crowding_dist[x[0]], reverse=True)
                    needed = cfg.pop_size - len(new_pop_idx)
                    selected = [feasible_idx[remaining[sorted_by_crowding[i][1]]] 
                              for i in range(needed)]
                    new_pop_idx.extend(selected)
                    break
        
        # Fill remaining slots with best infeasible solutions if needed
        if len(new_pop_idx) < cfg.pop_size and infeasible_idx:
            remaining_slots = cfg.pop_size - len(new_pop_idx)
            # Sort by constraint violation (assume sum of objectives as proxy)
            infeasible_sorted = sorted(infeasible_idx, 
                                     key=lambda i: sum(combined_metrics[i]))
            new_pop_idx.extend(infeasible_sorted[:remaining_slots])
        
        # Update population
        pop = [combined[i] for i in new_pop_idx[:cfg.pop_size]]
        metrics = [combined_metrics[i] for i in new_pop_idx[:cfg.pop_size]]
        feas = [combined_feas[i] for i in new_pop_idx[:cfg.pop_size]]
    
    # Return final Pareto front
    feasible_idx = [i for i, ok in enumerate(feas) if ok]
    if feasible_idx:
        feasible_objs = [metrics[i] for i in feasible_idx]
        front_rel = pareto_front(feasible_objs)
        front_abs = [feasible_idx[i] for i in front_rel]
        return [(pop[i], metrics[i], feas[i]) for i in front_abs]
    else:
        # No feasible solutions found
        return [(pop[0], metrics[0], feas[0])]

# ============================== Enhanced Demo ========================================

def run_demo():
    print("=" * 70)
    print("NIDO - Neutral Inverse Design Orchestrator")
    print("Safe, Domain-Agnostic Multi-Objective Optimization")
    print("=" * 70)
    
    cfg = RunConfig(generations=50, pop_size=100)
    
    # Test different safe simulators
    simulators = {
        "Math_Rastrigin_Sphere": ToyMathSimulator(dim=cfg.dim, function_type="rastrigin_sphere"),
        "Math_ZDT1": ToyMathSimulator(dim=cfg.dim, function_type="zdt1"),
        "Mechanical_Truss": MechanicalTrussSimulator(dim=cfg.dim),
        "RF_Antenna": RFAntennaSimulator(dim=cfg.dim)
    }
    
    for name, sim in simulators.items():
        print(f"\nTesting {name}")
        print(f"Safety Domain: {sim.safety_domain}")
        
        # Define problem based on simulator
        if "Math" in name:
            problem = Problem(
                objectives=[
                    Objective("f1", lambda x, s=sim: s.evaluate(x)["f1"], minimize=True),
                    Objective("f2", lambda x, s=sim: s.evaluate(x)["f2"], minimize=True),
                ],
                constraints=[
                    Constraint("feasible", lambda x, s=sim: s.feasible(x)),
                ],
                bounds=([cfg.bounds_low]*cfg.dim, [cfg.bounds_high]*cfg.dim),
                name=name
            )
        elif "Mechanical" in name:
            problem = Problem(
                objectives=[
                    Objective("weight", lambda x, s=sim: s.evaluate(x)["weight"], minimize=True),
                    Objective("deflection", lambda x, s=sim: s.evaluate(x)["deflection"], minimize=True),
                ],
                constraints=[
                    Constraint("feasible", lambda x, s=sim: s.feasible(x)),
                ],
                bounds=([cfg.bounds_low]*cfg.dim, [cfg.bounds_high]*cfg.dim),
                name=name
            )
        else:  # RF Antenna
            problem = Problem(
                objectives=[
                    Objective("freq_error", lambda x, s=sim: s.evaluate(x)["freq_error"], minimize=True),
                    Objective("size", lambda x, s=sim: s.evaluate(x)["size"], minimize=True),
                ],
                constraints=[
                    Constraint("feasible", lambda x, s=sim: s.feasible(x)),
                ],
                bounds=([cfg.bounds_low]*cfg.dim, [cfg.bounds_high]*cfg.dim),
                name=name
            )
        
        # Run optimization
        log_path = f"runs/nido_{name.lower()}.jsonl"
        logger = Logger(log_path)
        
        try:
            front = evolve(problem, cfg, logger, sim)
            
            print(f"  Pareto front size: {len(front)}")
            print(f"  Results logged to: {log_path}")
            
            # Show best solutions
            for i, (x, objs, feasible) in enumerate(front[:3]):
                print(f"  Solution {i+1}: objectives={[f'{obj:.4f}' for obj in objs]}, feasible={feasible}")
        
        except Exception as e:
            print(f"  Error during optimization: {e}")
    
    print("\n" + "=" * 70)
    print("Demo complete. All simulators operate in safe domains only.")
    print("Framework ready for extension with additional safe simulators.")
    print("=" * 70)

if __name__ == "__main__":
    run_demo()