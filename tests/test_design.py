"""
Step 7.3: Tests for the NSGA-II inverse design tool.
A smaller budget than the default keeps the tests fast. Note: with too small a
budget (e.g. 20 x 25) the 4-variable IA search had not converged and the
lightest IA design looked 4x heavier, a reminder to check convergence.

Run from the project root:
    python -m pytest tests -v
"""

import pytest

from src.tools.band_structure import band_structure
from src.tools.design import design_lattice

FAST = {"pop_size": 30, "n_gen": 40, "seed": 1}
TARGET = (2.5, 3.5)


@pytest.fixture(scope="module")
def lr_result():
    return design_lattice(*TARGET, mechanism="local_resonator", **FAST)


@pytest.fixture(scope="module")
def ia_result():
    return design_lattice(*TARGET, mechanism="inertial_amplification", **FAST)


def test_designs_really_cover_the_target(ia_result):
    """Re-check every design with the solver: its gap must contain the target range."""
    assert ia_result["feasible"]
    for design in ia_result["designs"]:
        gaps = band_structure("inertial_amplification", **design["params"])["gaps"]
        assert any(g["lower_hz"] <= TARGET[0] + 1e-6 and g["upper_hz"] >= TARGET[1] - 1e-6
                   for g in gaps)


def test_pareto_front_trades_mass_for_width(ia_result):
    """On a Pareto front, a heavier design must give a wider gap; otherwise it is dominated."""
    widths = [d["gap"]["gap_to_midgap"] for d in ia_result["designs"]]
    masses = [d["added_mass_ratio"] for d in ia_result["designs"]]
    assert masses == sorted(masses)
    assert all(later >= earlier - 1e-3 for earlier, later in zip(widths, widths[1:]))


def test_inertial_amplification_needs_less_added_mass(lr_result, ia_result):
    """Ideal inertial amplification covers the same target with far less added mass
    than a plain local resonator (the main claim of the IA papers)."""
    lightest_lr = lr_result["designs"][0]["added_mass_ratio"]
    lightest_ia = ia_result["designs"][0]["added_mass_ratio"]
    assert lightest_ia < 0.5 * lightest_lr


def test_joint_stiffness_removes_the_advantage(ia_result):
    """Flexible joints weaken inertial amplification (Banerjee et al. 2021, Sec. 3.4)."""
    stiff_joints = design_lattice(*TARGET, mechanism="inertial_amplification", k_a=20.0, **FAST)
    assert stiff_joints["designs"][0]["added_mass_ratio"] > ia_result["designs"][0]["added_mass_ratio"]


def test_impossible_target_is_reported():
    """A local resonator cannot block 1 to 100 Hz with at most 100% added mass."""
    result = design_lattice(1.0, 100.0, mechanism="local_resonator", **FAST)
    assert not result["feasible"]


def test_invalid_inputs_raise_errors():
    with pytest.raises(ValueError):
        design_lattice(5.0, 2.0)
    with pytest.raises(ValueError, match="Unknown mechanism"):
        design_lattice(1.0, 2.0, mechanism="magic")
