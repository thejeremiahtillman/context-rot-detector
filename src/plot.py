from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_results(results: list[dict], rot_point: float | None, threshold: float, output_path: str) -> None:
    depths = [r["depth"] for r in results]
    accuracies = [r["accuracy"] for r in results]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(depths, accuracies, marker="o", label="recall accuracy")
    ax.axhline(threshold, color="gray", linestyle="--", label=f"threshold ({threshold})")
    if rot_point is not None:
        ax.axvline(rot_point, color="red", linestyle="--", label=f"rot point (~{int(rot_point)} tokens)")
    ax.set_xlabel("context depth (tokens)")
    ax.set_ylabel("probe recall accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Context-rot: probe recall accuracy vs. context depth")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
