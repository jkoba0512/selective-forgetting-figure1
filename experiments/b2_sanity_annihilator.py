"""Numerical sanity checks for the payload-annihilator argument.

Claim 1: the online switching family z_j = e^{-dt r_j} z_{j-1} + b_j has the one-dimensional
        sufficient statistic z_{j0}, so junction packing gives no width lower bound (outputs
        coincide under a common continuation).
Claim 2: under a common selector sequence, some payload change Δb keeps the terminal sketch of
        n units identical while moving the target z = w·b by O(1) (diagonal P=1, n << L).
        This gives a readout-independent error lower bound.

Run: uv run python experiments/b2_sanity_annihilator.py
"""
import numpy as np
from scipy.linalg import orth
from scipy.optimize import linprog

rng = np.random.default_rng(0)
DT = 0.3


def run(rs, bs, z0=0.0):
    z = z0
    out = []
    for r, b in zip(rs, bs):
        z = np.exp(-DT * r) * z + b
        out.append(z)
    return np.array(out)


def claim1_sufficient_statistic():
    L0 = 12
    r1, b1 = rng.uniform(0.1, 1, L0), rng.uniform(-1, 1, L0)
    r2, b2 = rng.uniform(0.1, 1, L0), rng.uniform(-1, 1, L0)
    b2 = b2.copy()
    b2[-1] += run(r1, b1)[-1] - run(r2, b2)[-1]  # match z_{j0}
    rc, bc = rng.uniform(0.1, 1, 20), rng.uniform(-1, 1, 20)
    o1 = run(rc, bc, z0=run(r1, b1)[-1])
    o2 = run(rc, bc, z0=run(r2, b2)[-1])
    diff = np.abs(o1 - o2).max()
    print(f"[claim1] max future output diff = {diff:.3e}  (expect 0)")
    assert diff < 1e-12


def box_annihilator_gap(S, w):
    """Compute max |w·d| subject to Sd=0 and ||d||_inf<=1."""
    row_basis = orth(S.T).T
    best_gap, best_db = -np.inf, None
    for sign in (-1.0, 1.0):
        result = linprog(
            sign * w,
            A_eq=row_basis,
            b_eq=np.zeros(row_basis.shape[0]),
            bounds=(-1, 1),
        )
        assert result.success, result.message
        gap = abs(w @ result.x)
        if gap > best_gap:
            best_gap, best_db = gap, result.x
    assert np.abs(row_basis @ best_db).max() < 1e-8
    return best_gap


def annihilator_gap(L, n, seed):
    """Compute the annihilator gap under the box constraint exactly by linear programming."""
    g = np.random.default_rng(seed)
    r = g.uniform(0.1, 1, L)
    a = g.uniform(0.2, 0.95, n)
    S = np.array([[ai ** (L - 1 - k) for k in range(L)] for ai in a])
    w = np.array([np.exp(-DT * np.sum(r[k + 1:])) for k in range(L)])
    return box_annihilator_gap(S, w)


def claim2_gap_curve():
    L = 40
    print(f"[claim2] L={L}, exact LP gap (mean over 20 seeds)")
    # Stop before the positive-Vandermonde rows lose numerical rank in
    # float64; larger n requires arbitrary-precision linear programming.
    for n in (2, 4, 6, 8, 10, 12, 14, 16):
        gaps = [annihilator_gap(L, n, s) for s in range(20)]
        print(f"  n={n:3d}: gap mean={np.mean(gaps):.4f}  min={np.min(gaps):.4f}")


def switching_weights(rates):
    suffix = np.cumsum(rates[::-1])[::-1] - rates
    return np.exp(-suffix)


def clipped_bank(rates, n, budget, *, kappa):
    """Candidate diagonal bank with log-spaced clamped rate bands."""
    r_min, r_max = 1.0 / kappa, 1.0
    if budget >= r_max / r_min:
        lower = np.full(n, r_min)
    else:
        lower = np.geomspace(r_min, r_max / budget, n)
    rows = []
    for ell in lower:
        q = np.clip(rates, ell, budget * ell)
        rows.append(switching_weights(q))
    return np.asarray(rows)


def selector_sequences(kappa, length, seed):
    g = np.random.default_rng(seed)
    slow, fast = 1.0 / kappa, 1.0
    block = max(1, kappa // 2)
    alternating = np.where((np.arange(length) // block) % 2 == 0, slow, fast)
    random_log = np.exp(g.uniform(np.log(slow), np.log(fast), length))
    random_binary = g.choice([slow, fast], length)
    sparse_fast = np.where(g.random(length) < 1.0 / kappa, fast, slow)
    return (alternating, random_log, random_binary, sparse_fast)


def claim3_kappa_p_sweep():
    print("[claim3] candidate clipped-bank adversarial gap (max over selectors/seeds)")
    for kappa in (4, 8, 16):
        length = 3 * kappa
        for n in (2, 4, 8):
            fields = []
            budgets = sorted({1.0, 1.5, 2.0, 4.0, float(kappa)})
            for budget in budgets:
                gaps = []
                for seed in range(5):
                    for rates in selector_sequences(kappa, length, seed):
                        S = clipped_bank(rates, n, budget, kappa=kappa)
                        gaps.append(box_annihilator_gap(S, switching_weights(rates)))
                fields.append(f"P={budget:g}:{max(gaps):.3g}")
            print(f"  kappa={kappa:2d} L={length:2d} n={n:2d}  " + "  ".join(fields))


def claim4_hankel_spectrum():
    print("[claim4] Hankel bridge rank (threshold sigma/sqrt(m) > 1e-3)")
    for kappa in (4, 8, 16, 32):
        length = 4 * kappa
        p = (length + 1) // 2
        q = length - p + 1
        candidates = []
        for seed in range(20):
            for kind, rates in enumerate(selector_sequences(kappa, length, seed)):
                w = switching_weights(rates)
                H = np.array([[w[i + j] for j in range(q)] for i in range(p)])
                singular = np.linalg.svd(H, compute_uv=False) / np.sqrt(min(p, q))
                candidates.append((int(np.sum(singular > 1e-3)), kind, seed, singular))
        block = next(item for item in candidates if item[1] == 0)
        best = max(candidates, key=lambda item: item[0])
        kinds = ("block", "log-random", "binary-random", "sparse-fast")
        print(
            f"  kappa={kappa:2d} L={length:3d}: "
            f"block-rank={block[0]:2d}  best-rank={best[0]:2d} "
            f"({kinds[best[1]]}, seed={best[2]})"
        )


def claim5_single_level_vandermonde_counterexample():
    """Far-away exponentials exactly interpolate one target on a finite window."""
    target_rate, budget, window = 1.0, 2.0, 6
    unit_rates = np.linspace(0.20, 0.45, window + 1)
    assert np.all(np.log(target_rate / unit_rates) > np.log(budget))
    ages = np.arange(window + 1)
    basis = np.exp(-np.outer(ages, unit_rates))
    target = np.exp(-target_rate * ages)
    coefficients = np.linalg.solve(basis, target)
    residual = np.max(np.abs(basis @ coefficients - target))
    print(
        "[claim5] single-level far-rate interpolation: "
        f"window={window}, width={window + 1}, residual={residual:.3e}, "
        f"max|coef|={np.max(np.abs(coefficients)):.3e}"
    )
    assert residual < 1e-8


if __name__ == "__main__":
    claim1_sufficient_statistic()
    claim2_gap_curve()
    claim3_kappa_p_sweep()
    claim4_hankel_spectrum()
    claim5_single_level_vandermonde_counterexample()
