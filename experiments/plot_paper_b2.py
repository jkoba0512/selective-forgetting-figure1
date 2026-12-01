"""Generate the two figures for the endpoint separation.

Run from the repository root with

    uv run python experiments/plot_paper_b2.py

Figures are written to paper/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from b2_sanity_annihilator import (
    box_annihilator_gap,
    clipped_bank,
    selector_sequences,
    switching_weights,
)


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "paper" / "figures"


def candidate_bank_gaps(kappa, width, budget, seeds=range(8)):
    """Worst exact annihilator gap over a fixed deterministic test suite."""
    length = 3 * kappa
    gaps = []
    for seed in seeds:
        for rates in selector_sequences(kappa, length, seed):
            sketch = clipped_bank(rates, width, budget, kappa=kappa)
            gaps.append(box_annihilator_gap(sketch, switching_weights(rates)))
    return max(gaps)


def plot_clipped_bank():
    width = 8
    fig, ax = plt.subplots(figsize=(5.4, 3.5), constrained_layout=True)
    for kappa, marker in ((4, "o"), (8, "s"), (16, "^")):
        budgets = sorted({1.0, 1.5, 2.0, 4.0, 8.0, float(kappa)})
        budgets = [budget for budget in budgets if budget <= kappa]
        gaps = [candidate_bank_gaps(kappa, width, budget) for budget in budgets]
        ax.plot(
            np.asarray(budgets) / kappa,
            gaps,
            marker=marker,
            linewidth=1.6,
            label=rf"$\kappa={kappa}$",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel(r"normalized selectivity budget $P/\kappa$")
    ax.set_ylabel(r"worst tested annihilator gap")
    ax.set_title(rf"Canonical clipped bank ($n={width}$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(FIGURE_DIR / "clipped_bank_gap.pdf", bbox_inches="tight")
    plt.close(fig)


def hankel_effective_rank(rates, threshold=1e-3):
    weights = switching_weights(rates)
    length = len(weights)
    rows = (length + 1) // 2
    columns = length - rows + 1
    hankel = np.array(
        [[weights[i + j] for j in range(columns)] for i in range(rows)]
    )
    singular = np.linalg.svd(hankel, compute_uv=False) / np.sqrt(min(rows, columns))
    return int(np.sum(singular > threshold))


def plot_hankel_rank():
    kappas = np.array([4, 8, 16, 32])
    best_ranks = []
    for kappa in kappas:
        length = 4 * kappa
        ranks = []
        for seed in range(20):
            sequences = selector_sequences(kappa, length, seed)
            ranks.extend(hankel_effective_rank(rates) for rates in sequences)
        best_ranks.append(max(ranks))

    fig, ax = plt.subplots(figsize=(5.4, 3.5), constrained_layout=True)
    ax.plot(kappas, best_ranks, "o-", linewidth=1.8, label="best tested sequence")
    slope, intercept = np.polyfit(kappas, best_ranks, 1)
    ax.plot(
        kappas,
        slope * kappas + intercept,
        "--",
        linewidth=1.2,
        label=rf"linear fit: ${slope:.2f}\kappa{intercept:+.1f}$",
    )
    ax.set_xlabel(r"time-warp ratio $\kappa$")
    ax.set_ylabel(r"effective Hankel rank")
    ax.set_title(r"threshold $\sigma_j(H)/\sqrt{m}>10^{-3}$")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(FIGURE_DIR / "hankel_effective_rank.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"effective ranks: {dict(zip(kappas.tolist(), best_ranks))}")


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plot_clipped_bank()
    plot_hankel_rank()
    print(f"wrote figures to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
