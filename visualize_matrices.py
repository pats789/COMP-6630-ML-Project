"""
Visualization and Analysis for Test Matrices 1 & 2
Generates publication-quality comparison charts, Pareto curves,
and error scaling trends from the experiment CSV logs.
"""

import os
import csv
import numpy as np
import matplotlib.pyplot as plt


def load_csv_data(filepath: str) -> dict:
    """Loads CSV log file into a dictionary of lists/arrays."""
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError(f"No data found in {filepath}")

    data = {k: [] for k in rows[0].keys()}
    for row in rows:
        for k, v in row.items():
            try:
                data[k].append(float(v))
            except ValueError:
                data[k].append(v)

    for k in data:
        if isinstance(data[k][0], float):
            data[k] = np.array(data[k])
    return data


def plot_matrix_1_noise_analysis(
    csv_path: str = "experiment_results/matrix1_noise_results.csv",
    output_png: str = "experiment_results/matrix1_noise_analysis.png",
):
    """
    Plots sensitivity and robustness of PINN against varying PTV noise levels.
    """
    data = load_csv_data(csv_path)
    noise_pct = data["noise_level"] * 100.0
    err_vel = data["rel_l2_vel"] * 100.0
    err_u = data["rel_l2_u"] * 100.0
    err_v = data["rel_l2_v"] * 100.0
    loss_data = data["final_loss_data"]
    loss_pde = data["final_loss_pde"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # 1. Reconstruction Error vs Noise Level
    axes[0].plot(noise_pct, err_vel, "o-", color="darkred", linewidth=2.0, markersize=7, label="Total Velocity Error")
    axes[0].plot(noise_pct, err_u, "s--", color="royalblue", linewidth=1.5, markersize=6, label="$u$-component Error")
    axes[0].plot(noise_pct, err_v, "^--", color="forestgreen", linewidth=1.5, markersize=6, label="$v$-component Error")
    axes[0].set_xlabel("PTV Measurement Noise $\\sigma$ (%)", fontsize=11)
    axes[0].set_ylabel("Relative $L_2$ Error on DNS Grid (%)", fontsize=11)
    axes[0].set_title("Matrix 1: Field Reconstruction Error vs Data Noise", fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(fontsize=10)

    # 2. Data Loss vs Physics Loss Scaling
    ax2 = axes[1]
    w = 0.35
    x_indices = np.arange(len(noise_pct))
    ax2.bar(x_indices - w/2, loss_data, width=w, color="crimson", alpha=0.8, label="Data Loss $\\mathcal{L}_{data}$")
    ax2.bar(x_indices + w/2, loss_pde, width=w, color="navy", alpha=0.8, label="Physics Loss $\\mathcal{L}_{pde}$")
    ax2.set_xticks(x_indices)
    ax2.set_xticklabels([f"{val:.0f}%" for val in noise_pct])
    ax2.set_xlabel("PTV Measurement Noise $\\sigma$", fontsize=11)
    ax2.set_ylabel("Final Loss Value", fontsize=11)
    ax2.set_yscale("log")
    ax2.set_title("Matrix 1: Data Loss vs Physics Regularization", fontsize=12)
    ax2.grid(True, which="both", linestyle="--", alpha=0.5)
    ax2.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved Matrix 1 analysis plot to {output_png}")


def plot_matrix_2_model_hyperparams_analysis(
    csv_path: str = "experiment_results/matrix2_model_hyperparams_results.csv",
    output_png: str = "experiment_results/matrix2_model_hyperparams_analysis.png",
):
    """
    Plots sensitivity to MODEL HYPERPARAMETERS under constant 2% noise:
      - Network Architecture (Capacity & Depth)
      - Activation Functions (tanh vs silu vs gelu)
      - Physics Loss Weighting (w_pde)
      - Learning Rate (lr)
    """
    data = load_csv_data(csv_path)
    exp_ids = list(data["exp_id"])
    err_vel = data["rel_l2_vel"] * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=150)

    # Subplot (0, 0): Network Capacity (Architecture)
    arch_mask = [exp.startswith("M2A_arch") for exp in exp_ids]
    arch_names = [data["arch"][i] for i, m in enumerate(arch_mask) if m]
    arch_params = data["n_params"][arch_mask]
    arch_errs = err_vel[arch_mask]

    bars0 = axes[0, 0].bar(arch_names, arch_errs, color="royalblue", alpha=0.85, width=0.5)
    axes[0, 0].set_xlabel("Architecture (Layers x Neurons)", fontsize=11)
    axes[0, 0].set_ylabel("Relative $L_2$ Velocity Error (%)", fontsize=11)
    axes[0, 0].set_title("Effect of Network Capacity & Depth", fontsize=12)
    axes[0, 0].grid(True, axis="y", linestyle="--", alpha=0.6)
    for i, bar in enumerate(bars0):
        yval = bar.get_height()
        p_count = int(arch_params[i])
        axes[0, 0].text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}%\n({p_count:,} p)", ha="center", va="bottom", fontsize=9)

    # Subplot (0, 1): Activation Functions
    act_mask = [(exp.startswith("M2B_act") or exp == "M2A_arch_4x48") for exp in exp_ids]
    act_names = [data["activation"][i] for i, m in enumerate(act_mask) if m]
    act_errs = err_vel[act_mask]

    bars1 = axes[0, 1].bar(act_names, act_errs, color=["firebrick", "darkorange", "forestgreen"], alpha=0.85, width=0.45)
    axes[0, 1].set_xlabel("Activation Function", fontsize=11)
    axes[0, 1].set_ylabel("Relative $L_2$ Velocity Error (%)", fontsize=11)
    axes[0, 1].set_title("Effect of Activation Function Smoothness", fontsize=12)
    axes[0, 1].grid(True, axis="y", linestyle="--", alpha=0.6)
    for bar in bars1:
        yval = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2.0, yval + 0.3, f"{yval:.1f}%", ha="center", va="bottom", fontsize=10)

    # Subplot (1, 0): Physics Loss Weighting w_pde
    wpde_mask = [(exp.startswith("M2C_wpde") or exp == "M2A_arch_4x48") for exp in exp_ids]
    wpde_vals = data["w_pde"][wpde_mask]
    wpde_errs = err_vel[wpde_mask]
    sort_w = np.argsort(wpde_vals)

    axes[1, 0].plot(wpde_vals[sort_w], wpde_errs[sort_w], "D-", color="purple", linewidth=2.0, markersize=8)
    axes[1, 0].set_xlabel("Physics Loss Weight $w_{pde}$", fontsize=11)
    axes[1, 0].set_ylabel("Relative $L_2$ Velocity Error (%)", fontsize=11)
    axes[1, 0].set_title("Effect of Physics Regularization Weight ($w_{pde}$)", fontsize=12)
    axes[1, 0].grid(True, linestyle="--", alpha=0.6)
    axes[1, 0].set_xscale("log")

    # Subplot (1, 1): Learning Rate Sensitivity
    lr_mask = [(exp.startswith("M2D_lr") or exp == "M2A_arch_4x48") for exp in exp_ids]
    lr_vals = data["lr"][lr_mask]
    lr_errs = err_vel[lr_mask]
    sort_lr = np.argsort(lr_vals)

    axes[1, 1].plot(lr_vals[sort_lr], lr_errs[sort_lr], "o-", color="teal", linewidth=2.0, markersize=8)
    axes[1, 1].set_xlabel("Initial Learning Rate ($lr$)", fontsize=11)
    axes[1, 1].set_ylabel("Relative $L_2$ Velocity Error (%)", fontsize=11)
    axes[1, 1].set_title("Effect of Optimizer Initial Learning Rate", fontsize=12)
    axes[1, 1].grid(True, linestyle="--", alpha=0.6)
    axes[1, 1].set_xscale("log")

    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved Matrix 2 analysis plot to {output_png}")


if __name__ == "__main__":
    if os.path.exists("experiment_results/matrix1_noise_results.csv"):
        plot_matrix_1_noise_analysis()
    if os.path.exists("experiment_results/matrix2_model_hyperparams_results.csv"):
        plot_matrix_2_model_hyperparams_analysis()
