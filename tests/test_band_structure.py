"""
Step 7.1: Tests for the dispersion solver.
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
