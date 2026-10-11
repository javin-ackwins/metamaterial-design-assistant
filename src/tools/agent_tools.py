"""
Step 7.4: Tools for the agent
-----------------------------
The agent (Step 8) never sees the Python code below. It only sees each tool's
NAME, DESCRIPTION and INPUT SCHEMA, and decides from those alone when to call
a tool and with which arguments. So the descriptions are written for the LLM:
what the tool does, when to use it, the units, and what it returns.

Tools never raise errors at the agent: they return {"error": "..."} with a hint,
so the agent can correct its arguments and try again.

Quick manual test, run from the project root:
    python -m src.tools.agent_tools
"""

from hashlib import md5
from typing import Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.tools.band_structure import band_structure, plot_dispersion
from src.tools.design import ASSUMPTIONS, design_lattice

# Parameters each lattice needs (used for helpful error messages)
REQUIRED = {
    "diatomic": ["m1", "m2", "k"],
    "local_resonator": ["m", "k", "m_r", "k_r"],
    "inertial_amplification": ["m", "k", "m_a", "angle_deg"],
}
OPTIONAL = {"inertial_amplification": ["k_a", "m_r", "k_r"]}


def _round(value, digits=4):
    return float(f"{value:.{digits}g}")


def _gap_summary(gap):
    if gap is None:
        return None
    return {"lower_hz": _round(gap["lower_hz"]), "upper_hz": _round(gap["upper_hz"]),
            "gap_to_midgap": _round(gap["gap_to_midgap"], 3)}


# ---------------------------------------------------------------------------
# 1. Literature search (the RAG system from Steps 4-5)
# ---------------------------------------------------------------------------
class SearchPapersInput(BaseModel):
    query: str = Field(description="What to look up, written as a clear question or topic, "
                                   "e.g. 'mechanism of inertial amplification band gaps'.")


@tool("search_papers", args_schema=SearchPapersInput)
def search_papers(query: str) -> str:
    """Search 37 research papers on phononic crystals, acoustic/elastic metamaterials,
    inertial amplification, band-gap optimization and machine learning for metamaterial
    design. Use it for questions about theory, mechanisms, published results, methods or
    comparisons from the literature. Returns numbered excerpts with paper title, authors,
    year and page. Each excerpt starts with its citation, e.g. (Banerjee et al., 2021, p. 1):
    copy that citation exactly. Do not use it for numerical calculations: use
    compute_band_structure or design_lattice for those. Do not call it just to add
    background to a calculation or design result unless the user asked for an explanation."""
    from src.rag.qa import short_authors       # imported here: loads the embedding model
    from src.rag.retriever import search
    from src.rag.config import TOP_K

    hits = search(query, k=TOP_K)
    if not hits:
        return "No relevant excerpts found."
    # Label each excerpt with a ready-made citation instead of a number like [1],
    # so the agent cites (author, year, page), which the user can actually look up.
    blocks = [f"Excerpt from ({short_authors(h['authors'])}, {h['year']}, p. {h['page']}), "
              f"\"{h['title']}\":\n{h['text']}" for h in hits]
    return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# 2. Band structure of a given lattice (Steps 7.1-7.2)
# ---------------------------------------------------------------------------
class BandStructureInput(BaseModel):
    lattice: Literal["diatomic", "local_resonator", "inertial_amplification"] = Field(
        description="'diatomic': two masses m1, m2 joined by springs k (Bragg gap). "
                    "'local_resonator': masses m on springs k, each carrying a resonator "
                    "m_r on spring k_r (local resonance gap). 'inertial_amplification': "
                    "masses m on springs k with levered masses m_a at angle angle_deg, "
                    "optional joint stiffness k_a and optional resonator m_r, k_r.")
    m: Optional[float] = Field(None, description="Main mass per unit cell [kg].")
    k: Optional[float] = Field(None, description="Spring stiffness between cells [N/m].")
    m1: Optional[float] = Field(None, description="Diatomic only: first mass [kg].")
    m2: Optional[float] = Field(None, description="Diatomic only: second mass [kg].")
    m_r: Optional[float] = Field(None, description="Resonator mass [kg].")
    k_r: Optional[float] = Field(None, description="Resonator spring stiffness [N/m].")
    m_a: Optional[float] = Field(None, description="Levered (amplified) mass, each of the pair [kg].")
    angle_deg: Optional[float] = Field(None, description="Lever angle to the chain axis [degrees]; "
                                                         "smaller angle = stronger amplification.")
    k_a: Optional[float] = Field(None, description="Lever joint stiffness [N/m]; 0 = ideal rigid lever.")
    save_plot: bool = Field(False, description="Save a dispersion diagram and return its file path.")


@tool("compute_band_structure", args_schema=BandStructureInput)
def compute_band_structure(lattice: str, save_plot: bool = False, **values) -> dict:
    """Compute the dispersion (Bloch-wave band structure) of a 1D periodic mass-spring
    lattice with given parameters, and return its band gaps in Hz. Use it when the user
    gives specific masses and stiffnesses, or asks what band gap a particular design has.
    Returns each complete band gap (lower and upper edge in Hz, gap-to-midgap ratio) and
    the highest frequency that can propagate. SI units: kg, N/m, degrees."""
    allowed = REQUIRED[lattice] + OPTIONAL.get(lattice, [])
    params = {name: v for name, v in values.items() if v is not None and name in allowed}
    missing = [name for name in REQUIRED[lattice] if name not in params]
    if missing:
        return {"error": f"Missing parameters for '{lattice}': {', '.join(missing)}. "
                        f"Required: {', '.join(REQUIRED[lattice])}. Do not assume these "
                        f"values: ask the user for them."}
    if any(v < 0 for v in params.values()) or any(params[n] <= 0 for n in REQUIRED[lattice]):
        return {"error": "Masses, stiffnesses and angle must be positive numbers."}

    result = band_structure(lattice, **params)
    output = {
        "lattice": lattice,
        "params": params,
        "band_gaps": [_gap_summary(g) for g in result["gaps"]],
        "max_propagating_frequency_hz": _round(result["max_frequency_hz"]),
        "note": "1D lumped-parameter model; no waves propagate above max_propagating_frequency_hz.",
    }
    if save_plot:
        name = md5(str(sorted(params.items())).encode()).hexdigest()[:8]
        output["plot_path"] = plot_dispersion(result, f"data/plots/agent/{lattice}_{name}.png")
    return output


# ---------------------------------------------------------------------------
# 3. Inverse design (Step 7.3)
# ---------------------------------------------------------------------------
class DesignInput(BaseModel):
    f_min: float = Field(description="Lower end of the frequency range to block [Hz].")
    f_max: float = Field(description="Upper end of the frequency range to block [Hz].")
    mechanism: Literal["local_resonator", "inertial_amplification"] = Field(
        "inertial_amplification", description="Which band-gap mechanism to design.")
    m: float = Field(1.0, description="Host structure mass per unit cell [kg].")
    k: float = Field(1000.0, description="Host structure stiffness between cells [N/m].")
    k_a: float = Field(0.0, description="Lever joint stiffness [N/m] for inertial amplification; "
                                        "0 = ideal. Real joints are never ideal.")
    max_added_mass_ratio: Optional[float] = Field(
        None, description="Optional limit on added mass as a fraction of m, e.g. 0.2 for 20%.")


def _pick_designs(designs, n=5):
    """A few representative designs along the Pareto front: lightest to widest gap."""
    if len(designs) <= n:
        return designs
    step = (len(designs) - 1) / (n - 1)
    return [designs[round(i * step)] for i in range(n)]


@tool("design_lattice", args_schema=DesignInput)
def design_lattice_tool(f_min: float, f_max: float, mechanism: str = "inertial_amplification",
                        m: float = 1.0, k: float = 1000.0, k_a: float = 0.0,
                        max_added_mass_ratio: Optional[float] = None) -> dict:
    """Inverse design: find resonator / lever parameters whose band gap blocks vibrations
    between f_min and f_max Hz, using NSGA-II multi-objective optimization (minimize added
    mass, maximize gap width). Use it when the user wants a design that achieves a target
    band gap. Returns up to 5 Pareto-optimal designs from lightest to widest gap, whether
    the target is achievable, and the model assumptions. Takes about 5-15 seconds."""
    try:
        result = design_lattice(f_min, f_max, mechanism=mechanism, m=m, k=k, k_a=k_a,
                                max_added_mass_ratio=max_added_mass_ratio)
    except ValueError as e:
        return {"error": str(e)}
    return {
        "mechanism": mechanism,
        "target_hz": [f_min, f_max],
        "feasible": result["feasible"],
        "designs": [{"params": {n: _round(v) for n, v in d["params"].items()},
                     "added_mass_ratio": d["added_mass_ratio"],
                     "gap": _gap_summary(d["gap"]),
                     "covers_target": d["covers_target"]}
                    for d in _pick_designs(result["designs"])],
        "assumptions": result["assumptions"],
    }


# ---------------------------------------------------------------------------
# 4. Mechanism comparison (built on the design tool)
# ---------------------------------------------------------------------------
class CompareInput(BaseModel):
    f_min: float = Field(description="Lower end of the frequency range to block [Hz].")
    f_max: float = Field(description="Upper end of the frequency range to block [Hz].")
    m: float = Field(1.0, description="Host structure mass per unit cell [kg].")
    k: float = Field(1000.0, description="Host structure stiffness between cells [N/m].")
    k_a: float = Field(0.0, description="Lever joint stiffness [N/m] for inertial amplification.")


@tool("compare_mechanisms", args_schema=CompareInput)
def compare_mechanisms(f_min: float, f_max: float, m: float = 1.0, k: float = 1000.0,
                       k_a: float = 0.0) -> dict:
    """Compare local resonance and inertial amplification for blocking the same frequency
    range [f_min, f_max] Hz: for each mechanism, find the lightest design that achieves it
    and report its added mass and band gap. Use it when the user asks which mechanism is
    better, lighter or wider for a target range. Takes about 10-25 seconds."""
    if not 0 < f_min < f_max:
        return {"error": "Need 0 < f_min < f_max."}
    summary = {}
    for mechanism in ["local_resonator", "inertial_amplification"]:
        result = design_lattice(f_min, f_max, mechanism=mechanism, m=m, k=k, k_a=k_a)
        lightest = next((d for d in result["designs"] if d["covers_target"]), None)
        summary[mechanism] = (
            {"lightest_added_mass_ratio": lightest["added_mass_ratio"],
             "gap": _gap_summary(lightest["gap"]),
             "params": {n: _round(v) for n, v in lightest["params"].items()}}
            if lightest else {"feasible": False}
        )
    lr, ia = summary["local_resonator"], summary["inertial_amplification"]
    if "lightest_added_mass_ratio" in lr and "lightest_added_mass_ratio" in ia:
        summary["mass_saving_with_inertial_amplification"] = _round(
            1 - ia["lightest_added_mass_ratio"] / lr["lightest_added_mass_ratio"], 3)
    summary["assumptions"] = ASSUMPTIONS
    return summary


ALL_TOOLS = [search_papers, compute_band_structure, design_lattice_tool, compare_mechanisms]


if __name__ == "__main__":
    import json
    print("Tools the agent will see:\n")
    for t in ALL_TOOLS:
        print(f"- {t.name}: {t.description[:90]}...")
    print("\nExample call: compute_band_structure")
    out = compute_band_structure.invoke({"lattice": "local_resonator", "m": 1.0, "k": 1000.0,
                                         "m_r": 0.5, "k_r": 200.0})
    print(json.dumps(out, indent=2))
    print("\nExample of a helpful error (missing k_r):")
    print(compute_band_structure.invoke({"lattice": "local_resonator", "m": 1.0, "k": 1000.0,
                                         "m_r": 0.5}))
