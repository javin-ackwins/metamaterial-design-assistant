"""
Step 7.4: Tests for the agent tools: they are called the way the agent calls
them (tool.invoke with a dict), and must return useful errors instead of crashing.
search_papers is not tested here because it needs the vector database.

Run from the project root:
    python -m pytest tests -v
"""

from src.tools.agent_tools import (ALL_TOOLS, compare_mechanisms, compute_band_structure,
                                   design_lattice_tool)


def test_every_tool_has_a_name_description_and_schema():
    names = {t.name for t in ALL_TOOLS}
    assert names == {"search_papers", "compute_band_structure", "design_lattice", "compare_mechanisms"}
    for t in ALL_TOOLS:
        assert len(t.description) > 100           # the agent relies on these descriptions
        assert t.args                              # input schema is visible to the agent


def test_compute_band_structure_returns_gaps():
    out = compute_band_structure.invoke({"lattice": "diatomic", "m1": 2.0, "m2": 1.0, "k": 1000.0})
    assert out["band_gaps"][0]["lower_hz"] == 5.033
    assert out["band_gaps"][0]["upper_hz"] == 7.118


def test_compute_band_structure_ignores_irrelevant_parameters():
    """The agent may pass extra fields; only the ones the lattice uses are kept."""
    out = compute_band_structure.invoke({"lattice": "diatomic", "m1": 2.0, "m2": 1.0,
                                         "k": 1000.0, "m_r": 5.0})
    assert "m_r" not in out["params"]


def test_missing_parameters_give_a_helpful_error():
    out = compute_band_structure.invoke({"lattice": "local_resonator", "m": 1.0, "k": 1000.0})
    assert "error" in out and "m_r" in out["error"] and "k_r" in out["error"]


def test_negative_values_are_rejected():
    out = compute_band_structure.invoke({"lattice": "diatomic", "m1": -2.0, "m2": 1.0, "k": 1000.0})
    assert "error" in out


def test_plot_is_saved_when_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = compute_band_structure.invoke({"lattice": "local_resonator", "m": 1.0, "k": 1000.0,
                                         "m_r": 0.5, "k_r": 200.0, "save_plot": True})
    assert (tmp_path / out["plot_path"]).exists()


def test_design_tool_returns_at_most_five_designs():
    out = design_lattice_tool.invoke({"f_min": 2.5, "f_max": 3.5, "mechanism": "local_resonator"})
    assert out["feasible"] and 1 <= len(out["designs"]) <= 5
    masses = [d["added_mass_ratio"] for d in out["designs"]]
    assert masses == sorted(masses)


def test_design_tool_reports_bad_input_as_error():
    out = design_lattice_tool.invoke({"f_min": 5.0, "f_max": 2.0})
    assert "error" in out


def test_compare_mechanisms_reports_mass_saving():
    out = compare_mechanisms.invoke({"f_min": 2.5, "f_max": 3.5})
    assert out["mass_saving_with_inertial_amplification"] > 0.5
    assert "assumptions" in out
