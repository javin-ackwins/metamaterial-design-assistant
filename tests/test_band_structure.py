"""
Steps 7.1-7.2: Tests for the dispersion solver.
Each test compares the numerical solver with a known analytical result.

Run from the project root:
    python -m pytest tests -v
"""

import numpy as np
import pytest

from src.tools.band_structure import band_structure, diatomic_chain, dispersion

TWO_PI = 2 * np.pi


def test_equal_masses_have_no_gap():
    """Diatomic chain with m1 = m2 is a plain monatomic chain: no band gap,
    and the highest frequency is 2*sqrt(k/m)."""
    m, k = 1.0, 1000.0
    result = band_structure("diatomic", m1=m, m2=m, k=k)
    assert result["gaps"] == []
    assert result["max_frequency_hz"] == pytest.approx(2 * np.sqrt(k / m) / TWO_PI, rel=1e-6)


def test_diatomic_bragg_gap_edges():
    """Bragg gap edges at the zone edge: sqrt(2k/m_heavy) and sqrt(2k/m_light)."""
    m1, m2, k = 2.0, 1.0, 1000.0
    gaps = band_structure("diatomic", m1=m1, m2=m2, k=k)["gaps"]
    assert len(gaps) == 1
    assert gaps[0]["lower_hz"] == pytest.approx(np.sqrt(2 * k / m1) / TWO_PI, rel=1e-6)
    assert gaps[0]["upper_hz"] == pytest.approx(np.sqrt(2 * k / m2) / TWO_PI, rel=1e-6)


def test_diatomic_full_dispersion_matches_closed_form():
    """omega^2 = k(1/m1 + 1/m2) -/+ k*sqrt((1/m1 + 1/m2)^2 - 4 sin^2(mu/2) / (m1 m2))"""
    m1, m2, k = 3.0, 1.5, 500.0
    mus, freqs = dispersion(*diatomic_chain(m1, m2, k), n_points=51)
    s = 1 / m1 + 1 / m2
    root = np.sqrt(s**2 - 4 * np.sin(mus / 2) ** 2 / (m1 * m2))
    acoustic = np.sqrt(k * (s - root)) / TWO_PI
    optical = np.sqrt(k * (s + root)) / TWO_PI
    np.testing.assert_allclose(freqs[:, 0], acoustic, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(freqs[:, 1], optical, rtol=1e-6)


def test_local_resonator_gap_upper_edge():
    """Upper gap edge = resonator frequency * sqrt(1 + m_r/m)
    (Banerjee et al. 2021, Eq. 11, without inertial amplification)."""
    m, k, m_r, k_r = 1.0, 1000.0, 0.5, 200.0
    gaps = band_structure("local_resonator", m=m, k=k, m_r=m_r, k_r=k_r)["gaps"]
    omega_r = np.sqrt(k_r / m_r)
    assert len(gaps) == 1
    assert gaps[0]["upper_hz"] == pytest.approx(omega_r * np.sqrt(1 + m_r / m) / TWO_PI, rel=1e-6)


def test_local_resonator_gap_lower_edge():
    """At the lower edge (mu = pi) the effective-mass dispersion relation holds:
    omega^2 * M_eff(omega) = 4k, with M_eff = m + m_r / (1 - omega^2/omega_r^2)
    (Banerjee et al. 2021, Eqs. 2 and 10). The gap also opens below omega_r."""
    m, k, m_r, k_r = 1.0, 1000.0, 0.5, 200.0
    gap = band_structure("local_resonator", m=m, k=k, m_r=m_r, k_r=k_r)["gaps"][0]
    omega_r_sq = k_r / m_r
    w_sq = (gap["lower_hz"] * TWO_PI) ** 2
    m_eff = m + m_r / (1 - w_sq / omega_r_sq)
    assert w_sq * m_eff == pytest.approx(4 * k, rel=1e-6)
    assert gap["lower_hz"] < np.sqrt(omega_r_sq) / TWO_PI


def test_unknown_lattice_gives_clear_error():
    with pytest.raises(ValueError, match="Unknown lattice"):
        band_structure("triangle", k=1.0)


# ---------------------------------------------------------------------------
# Step 7.2: inertial amplification chain, checked against
# Banerjee, Adhikari & Hussein (2021), Int. J. Mech. Sci. 207, 106630
# Non-dimensional form: m = k = 1, so omega_s = sqrt(k/m) = 1 and Omega = omega.
# ---------------------------------------------------------------------------
def ia_params(beta, angle_deg=20.0, eta_a=0.0, theta_r=0.0, eta_r=0.0):
    """Convert the paper's non-dimensional parameters into physical ones (m = k = 1).
    beta = m_a / (2 m tan^2 a), eta_a^2 = k_a / (m_a omega_s^2),
    theta_r = m_r / m, eta_r^2 = k_r / (m_r omega_s^2)."""
    m_a = beta * 2 * np.tan(np.radians(angle_deg)) ** 2
    return {"m": 1.0, "k": 1.0, "m_a": m_a, "angle_deg": angle_deg,
            "k_a": eta_a**2 * m_a, "m_r": theta_r, "k_r": eta_r**2 * theta_r}


@pytest.mark.parametrize("beta, eta_a", [(1.0, 0.0), (1.0, 1.0), (2.0, 0.5), (0.3, 0.0)])
def test_ia_chain_edge_frequency(beta, eta_a):
    """Without a resonator the pass band ends at
    Omega_c = 2 sqrt((1 + 2 beta eta_a^2) / (1 + 4 beta))   (Eq. 16)."""
    result = band_structure("inertial_amplification", **ia_params(beta, eta_a=eta_a))
    omega_c = 2 * np.sqrt((1 + 2 * beta * eta_a**2) / (1 + 4 * beta))
    assert result["max_frequency_hz"] * TWO_PI == pytest.approx(omega_c, rel=1e-6)


def test_ia_chain_lowers_the_edge_frequency():
    """beta = 1, eta_a = 0 lowers the edge to 2/sqrt(5) = 0.894, i.e. a 55% shift
    compared with Omega = 2 for the plain chain (Eq. 17, Fig. 3)."""
    plain = band_structure("inertial_amplification", **ia_params(beta=1e-9))
    amplified = band_structure("inertial_amplification", **ia_params(beta=1.0))
    shift = 1 - amplified["max_frequency_hz"] / plain["max_frequency_hz"]
    assert shift == pytest.approx(1 - np.sqrt(1 / 5), rel=1e-6)


def test_ia_with_resonator_gap_edges():
    """With a local resonator (beta = 2, eta_r = 2, theta_r = 1, as in Fig. 6),
    the gap edges are the roots of Eq. 11:
        Omega^2 = (eps1 -/+ sqrt(eps2)) / 2
        eps1 = (4 + eta_r^2 (1 + 4 beta + theta_r)) / (1 + 4 beta)
        eps2 = (16 - 8 eta_r^2 (1 + 4 beta - theta_r) + eta_r^4 (1 + 4 beta + theta_r)^2) / (1 + 4 beta)^2
    """
    beta, eta_r, theta_r = 2.0, 2.0, 1.0
    gaps = band_structure("inertial_amplification",
                          **ia_params(beta, theta_r=theta_r, eta_r=eta_r))["gaps"]
    s = 1 + 4 * beta + theta_r
    eps1 = (4 + eta_r**2 * s) / (1 + 4 * beta)
    eps2 = (16 - 8 * eta_r**2 * (1 + 4 * beta - theta_r) + eta_r**4 * s**2) / (1 + 4 * beta) ** 2
    lower, upper = np.sqrt((eps1 - np.sqrt(eps2)) / 2), np.sqrt((eps1 + np.sqrt(eps2)) / 2)
    assert len(gaps) == 1
    assert gaps[0]["lower_hz"] * TWO_PI == pytest.approx(lower, rel=1e-6)
    assert gaps[0]["upper_hz"] * TWO_PI == pytest.approx(upper, rel=1e-6)


def test_ia_attenuation_peaks_lie_inside_the_gap():
    """The stiffness peak Omega_s = 1/sqrt(beta) and the mass peak Omega_m = eta_r
    both fall inside the gap in the coupled regime (Section 2.6, Fig. 4)."""
    beta, eta_r = 2.0, 2.0
    gap = band_structure("inertial_amplification",
                         **ia_params(beta, theta_r=1.0, eta_r=eta_r))["gaps"][0]
    lower, upper = gap["lower_hz"] * TWO_PI, gap["upper_hz"] * TWO_PI
    assert lower < 1 / np.sqrt(beta) < upper
    assert lower < eta_r < upper


def test_ia_without_levered_mass_is_a_local_resonator():
    """With m_a -> 0 the chain must reduce to the plain local resonator chain."""
    lr = band_structure("local_resonator", m=1.0, k=1000.0, m_r=0.5, k_r=200.0)["gaps"][0]
    ia = band_structure("inertial_amplification", m=1.0, k=1000.0, m_a=1e-12,
                        angle_deg=20.0, m_r=0.5, k_r=200.0)["gaps"][0]
    assert ia["lower_hz"] == pytest.approx(lr["lower_hz"], rel=1e-6)
    assert ia["upper_hz"] == pytest.approx(lr["upper_hz"], rel=1e-6)
