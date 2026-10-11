"""
Steps 7.1-7.2: Bloch-wave dispersion solver for 1D periodic lattices
---------------------------------------------------------------
A periodic lattice is described by one unit cell. Bloch's theorem says the
displacement in the next cell is the same as in this one, multiplied by
exp(i*mu), where mu = q*a is the dimensionless wavenumber (q = wavenumber,
a = cell length). Substituting this into the equations of motion gives

        K(mu) u = omega^2 M(mu) u

For each mu between 0 and pi (the irreducible Brillouin zone in 1D) we solve
this eigenvalue problem. The eigenvalues give the frequencies of the waves
that can travel; frequency ranges that no branch reaches are band gaps.

Run from the project root to see an example and save plots:
    python -m src.tools.band_structure
"""

from pathlib import Path

import numpy as np
from scipy.linalg import eigh


# ---------------------------------------------------------------------------
# 1. Lattice models: each returns the unit-cell matrices K(mu) and M(mu)
# ---------------------------------------------------------------------------
def diatomic_chain(m1, m2, k):
    """Two masses m1, m2 [kg] joined by identical springs k [N/m].

    Unequal masses open a BRAGG band gap at the edge of the Brillouin zone,
    between sqrt(2k/m_heavy) and sqrt(2k/m_light) (in rad/s).
    """
    def K(mu):
        c = -k * (1 + np.exp(-1j * mu))
        return np.array([[2 * k, c], [np.conj(c), 2 * k]])

    def M(mu):
        return np.diag([m1, m2]).astype(complex)

    return K, M


def local_resonator_chain(m, k, m_r, k_r):
    """Mass-in-mass chain: masses m [kg] joined by springs k [N/m], each carrying
    an internal resonator m_r [kg] on a spring k_r [N/m].

    The resonator opens a LOCAL RESONANCE band gap just below and above its own
    natural frequency sqrt(k_r / m_r), independent of the lattice spacing.
    """
    def K(mu):
        return np.array([[2 * k * (1 - np.cos(mu)) + k_r, -k_r],
                         [-k_r, k_r]], dtype=complex)

    def M(mu):
        return np.diag([m, m_r]).astype(complex)

    return K, M


def inertial_amplification_chain(m, k, m_a, angle_deg, k_a=0.0, m_r=0.0, k_r=0.0):
    """Inertially amplified chain (Banerjee, Adhikari & Hussein 2021).

    Base masses m [kg] joined by springs k [N/m]. Between neighbours sits a
    pair of levered masses m_a [kg] (each) on rigid links at angle angle_deg to
    the chain axis; a vertical spring k_a [N/m] models joint flexibility
    (k_a = 0 is maximum amplification). Optionally each base mass carries a
    local resonator m_r [kg] on a spring k_r [N/m].

    The levers amplify the motion of m_a by cot(angle), so the chain gains an
    extra mass  m_a / (2 tan^2(angle)) * 2(1 - cos mu)  and an extra stiffness
    k_a / tan^2(angle) * 2(1 - cos mu)  (from Eqs. 5-6 of the paper).
    The inertial amplification factor is  beta = m_a / (2 m tan^2(angle)).
    """
    tan_sq = np.tan(np.radians(angle_deg)) ** 2

    def K(mu):
        base = (k + k_a / tan_sq) * 2 * (1 - np.cos(mu))
        if m_r > 0:
            return np.array([[base + k_r, -k_r], [-k_r, k_r]], dtype=complex)
        return np.array([[base]], dtype=complex)

    def M(mu):
        base = m + m_a / (2 * tan_sq) * 2 * (1 - np.cos(mu))
        if m_r > 0:
            return np.diag([base, m_r]).astype(complex)
        return np.array([[base]], dtype=complex)

    return K, M


LATTICES = {
    "diatomic": diatomic_chain,
    "local_resonator": local_resonator_chain,
    "inertial_amplification": inertial_amplification_chain,
}


# ---------------------------------------------------------------------------
# 2. Solver
# ---------------------------------------------------------------------------
def dispersion(K, M, n_points=201):
    """Solve K(mu) u = omega^2 M(mu) u for mu from 0 to pi.

    Returns mus (n_points,) and freqs (n_points, n_branches) in Hz,
    with the branches sorted from lowest to highest.
    """
    mus = np.linspace(0, np.pi, n_points)
    freqs = []
    for mu in mus:
        omega_sq = eigh(K(mu), M(mu), eigvals_only=True).real
        omega_sq = np.clip(omega_sq, 0, None)   # remove tiny negative rounding errors
        freqs.append(np.sqrt(omega_sq) / (2 * np.pi))
    return mus, np.array(freqs)


def find_band_gaps(freqs, min_relative_width=1e-4):
    """Complete band gaps: ranges between the top of one branch and the
    bottom of the next one that no branch reaches."""
    tops, bottoms = freqs.max(axis=0), freqs.min(axis=0)
    gaps = []
    for i in range(freqs.shape[1] - 1):
        lower, upper = tops[i], bottoms[i + 1]
        midgap = (lower + upper) / 2
        if upper > lower and (upper - lower) / midgap > min_relative_width:
            gaps.append({
                "lower_hz": float(lower),
                "upper_hz": float(upper),
                "width_hz": float(upper - lower),
                "gap_to_midgap": float((upper - lower) / midgap),
            })
    return gaps


def band_structure(lattice, n_points=201, **params):
    """Compute the dispersion and band gaps of a named lattice."""
    if lattice not in LATTICES:
        raise ValueError(f"Unknown lattice '{lattice}'. Choose from: {', '.join(LATTICES)}")
    K, M = LATTICES[lattice](**params)
    mus, freqs = dispersion(K, M, n_points)
    return {
        "lattice": lattice,
        "params": params,
        "mus": mus,
        "freqs_hz": freqs,
        "gaps": find_band_gaps(freqs),
        "max_frequency_hz": float(freqs.max()),
    }


# ---------------------------------------------------------------------------
# 3. Plot
# ---------------------------------------------------------------------------
def plot_dispersion(result, path):
    """Save a dispersion diagram with band gaps shaded."""
    import matplotlib
    matplotlib.use("Agg")          # draw to a file, no window needed
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    for branch in result["freqs_hz"].T:
        ax.plot(result["mus"] / np.pi, branch, color="tab:blue")
    for gap in result["gaps"]:
        ax.axhspan(gap["lower_hz"], gap["upper_hz"], color="tab:orange", alpha=0.3,
                   label=f"gap {gap['lower_hz']:.2f}-{gap['upper_hz']:.2f} Hz")
    ax.set_xlabel("Wavenumber  qa / \u03c0")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlim(0, 1)
    ax.set_title(result["lattice"].replace("_", " ").title())
    if result["gaps"]:
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


# ---------------------------------------------------------------------------
# Example
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    examples = [
        ("diatomic", {"m1": 2.0, "m2": 1.0, "k": 1000.0}),
        ("local_resonator", {"m": 1.0, "k": 1000.0, "m_r": 0.5, "k_r": 200.0}),
        ("inertial_amplification", {"m": 1.0, "k": 1000.0, "m_a": 0.05, "angle_deg": 5.0,
                                    "m_r": 0.5, "k_r": 200.0}),
    ]
    for lattice, params in examples:
        result = band_structure(lattice, **params)
        print(f"\n{lattice}  {params}")
        if not result["gaps"]:
            print("  no complete band gap")
        for gap in result["gaps"]:
            print(f"  gap: {gap['lower_hz']:.3f} - {gap['upper_hz']:.3f} Hz "
                  f"(gap/midgap = {gap['gap_to_midgap']:.1%})")
        print(f"  no waves propagate above {result['max_frequency_hz']:.3f} Hz")
        saved = plot_dispersion(result, f"data/plots/{lattice}.png")
        print(f"  plot saved to {saved}")
