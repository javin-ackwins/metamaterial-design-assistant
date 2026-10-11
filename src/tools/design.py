"""
Step 7.3: Inverse design of metamaterial lattices with NSGA-II
--------------------------------------------------------------
Question this tool answers:
    "I want to block vibrations between f_min and f_max Hz in a structure with
     mass m and stiffness k. What resonator / lever parameters do that, and
     how little added mass can I get away with?"

It is a multi-objective optimisation (NSGA-II, via pymoo):
    objective 1: minimise the added mass ratio   (added mass per cell / m)
    objective 2: maximise the band gap width     (gap-to-midgap ratio)
    constraint : a band gap must cover the whole target range [f_min, f_max]
The result is a Pareto front: each design is "best" for a different balance
between light weight and a wide gap, so the user can pick the trade-off.

Run from the project root to see an example:
    python -m src.tools.design
"""

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize

from src.tools.band_structure import band_structure

TWO_PI = 2 * np.pi
FAST_POINTS = 41    # wavenumber points during the search (gap edges sit at mu = 0 or pi)
FINAL_POINTS = 201  # wavenumber points when checking the final designs

# Design variables for each mechanism: (name, lower bound, upper bound)
#   mass_ratio_a : levered mass m_a / m (each of the pair)
#   angle_deg    : lever angle (smaller = stronger amplification)
#   mass_ratio_r : resonator mass m_r / m
#   freq_ratio_r : resonator natural frequency / f_min
VARIABLES = {
    "local_resonator": [
        ("mass_ratio_r", 0.01, 1.0),
        ("freq_ratio_r", 0.3, 3.0),
    ],
    "inertial_amplification": [
        ("mass_ratio_a", 0.001, 0.25),
        ("angle_deg", 5.0, 40.0),   # 5 deg: smallest angle in the experimental papers
        ("mass_ratio_r", 0.01, 1.0),
        ("freq_ratio_r", 0.3, 3.0),
    ],
}


def to_params(mechanism, x, m, k, f_min, k_a=0.0):
    """Turn a design vector into the physical parameters of band_structure()."""
    v = dict(zip([name for name, _, _ in VARIABLES[mechanism]], x))
    m_r = v["mass_ratio_r"] * m
    k_r = m_r * (TWO_PI * v["freq_ratio_r"] * f_min) ** 2
    params = {"m": m, "k": k, "m_r": m_r, "k_r": k_r}
    added_mass = m_r
    if mechanism == "inertial_amplification":
        m_a = v["mass_ratio_a"] * m
        params.update(m_a=m_a, angle_deg=v["angle_deg"], k_a=k_a)
        added_mass += 2 * m_a          # a pair of levered masses per cell
    return params, added_mass / m


def best_gap(gaps, f_min, f_max):
    """The gap that best covers the target, and how much of the target it misses."""
    best, best_miss = None, np.inf
    for gap in gaps:
        miss = max(0.0, gap["lower_hz"] - f_min) + max(0.0, f_max - gap["upper_hz"])
        if miss < best_miss:
            best, best_miss = gap, miss
    return best, best_miss / (f_max - f_min)


class LatticeDesignProblem(ElementwiseProblem):
    def __init__(self, mechanism, m, k, f_min, f_max, k_a=0.0):
        self.mechanism, self.m, self.k, self.k_a = mechanism, m, k, k_a
        self.f_min, self.f_max = f_min, f_max
        bounds = VARIABLES[mechanism]
        super().__init__(n_var=len(bounds), n_obj=2, n_ieq_constr=1,
                         xl=np.array([lo for _, lo, _ in bounds]),
                         xu=np.array([hi for _, _, hi in bounds]))

    def _evaluate(self, x, out, *args, **kwargs):
        params, mass_ratio = to_params(self.mechanism, x, self.m, self.k, self.f_min, self.k_a)
        gaps = band_structure(self.mechanism, n_points=FAST_POINTS, **params)["gaps"]
        gap, miss = best_gap(gaps, self.f_min, self.f_max)
        width = gap["gap_to_midgap"] if gap else 0.0
        out["F"] = [mass_ratio, -width]   # pymoo minimises, so maximise width as -width
        out["G"] = [miss if gap else 1.0]  # <= 0 means the target range is fully covered


ASSUMPTIONS = (
    "1D lumped-parameter model. Inertial amplification designs assume rigid levers; "
    "joint stiffness k_a strongly weakens the effect (Banerjee et al. 2021, Sec. 3.4), "
    "so pass a realistic k_a for practical designs."
)


def design_lattice(f_min, f_max, mechanism="inertial_amplification", m=1.0, k=1000.0,
                   k_a=0.0, max_added_mass_ratio=None, pop_size=40, n_gen=60, seed=1):
    """Find lattice designs whose band gap covers [f_min, f_max] Hz.

    m, k  : mass [kg] and stiffness [N/m] of the host structure (one unit cell)
    k_a   : joint stiffness of the levers [N/m] (inertial amplification only; 0 = ideal)

    Returns a dict with 'feasible' and a list of Pareto-optimal 'designs',
    sorted from lightest to heaviest. Each design is re-checked with the full solver.
    """
    if not 0 < f_min < f_max:
        raise ValueError("Need 0 < f_min < f_max.")
    if mechanism not in VARIABLES:
        raise ValueError(f"Unknown mechanism '{mechanism}'. Choose from: {', '.join(VARIABLES)}")

    problem = LatticeDesignProblem(mechanism, m, k, f_min, f_max, k_a)
    res = minimize(problem, NSGA2(pop_size=pop_size), ("n_gen", n_gen), seed=seed, verbose=False)

    feasible = res.X is not None
    if feasible:
        X = np.atleast_2d(res.X)
    else:  # nothing covers the target: return the closest attempt
        pop = res.pop
        X = np.atleast_2d(pop.get("X")[np.argmin(pop.get("CV").ravel())])

    designs = []
    for x in X:
        params, mass_ratio = to_params(mechanism, x, m, k, f_min, k_a)
        result = band_structure(mechanism, n_points=FINAL_POINTS, **params)
        gap, miss = best_gap(result["gaps"], f_min, f_max)
        if max_added_mass_ratio is not None and mass_ratio > max_added_mass_ratio:
            continue
        designs.append({
            "params": {name: round(float(value), 6) for name, value in params.items()},
            "added_mass_ratio": round(float(mass_ratio), 4),
            "gap": gap,
            "covers_target": bool(gap is not None and miss <= 1e-6),
        })

    designs.sort(key=lambda d: d["added_mass_ratio"])
    if max_added_mass_ratio is not None and not designs:
        feasible = False
    return {
        "mechanism": mechanism,
        "target_hz": [f_min, f_max],
        "feasible": feasible and any(d["covers_target"] for d in designs),
        "designs": designs,
        "assumptions": ASSUMPTIONS,
    }


if __name__ == "__main__":
    target = (2.5, 3.5)
    runs = [("local_resonator", 0.0), ("inertial_amplification", 0.0), ("inertial_amplification", 20.0)]
    for mechanism, k_a in runs:
        result = design_lattice(*target, mechanism=mechanism, k_a=k_a)
        joints = f", joint stiffness {k_a:g} N/m" if mechanism == "inertial_amplification" else ""
        print(f"\n{mechanism}{joints}: block {target[0]}-{target[1]} Hz "
              f"-> {'feasible' if result['feasible'] else 'NOT feasible'}, "
              f"{len(result['designs'])} Pareto designs")
        for d in result["designs"][:: max(1, len(result["designs"]) // 5)]:
            g = d["gap"]
            print(f"  added mass {d['added_mass_ratio']:.3f} m  ->  gap {g['lower_hz']:.2f}-"
                  f"{g['upper_hz']:.2f} Hz (gap/midgap {g['gap_to_midgap']:.0%})")
