"""
Visualization and Diagnostics for 2D Lid-Driven Cavity Flow and PTV Particles
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional


def plot_flow_field_and_trajectories(
    flow_data: Dict[str, np.ndarray],
    ptv_data: Dict[str, np.ndarray],
    output_path: str = "cavity_ptv_trajectories.png",
    snapshot_idx: int = -1,
):
    """
    Plots the velocity magnitude and streamlines at a specified snapshot time,
    with all particle trajectories overlaid.
    """
    x = flow_data["x"]
    y = flow_data["y"]
    X, Y = np.meshgrid(x, y)

    t_snap = flow_data["times"][snapshot_idx]
    u_snap = flow_data["u"][snapshot_idx]
    v_snap = flow_data["v"][snapshot_idx]
    speed = np.sqrt(u_snap ** 2 + v_snap ** 2)

    traj = ptv_data["trajectories"]  # (Nt, Np, 2)
    n_times, n_p, _ = traj.shape

    fig, ax = plt.subplots(figsize=(8, 7), dpi=150)

    # 1. Background velocity contour
    cf = ax.contourf(X, Y, speed, levels=40, cmap="viridis", alpha=0.85)
    cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fluid Speed $|\\mathbf{u}|$", fontsize=11)

    # 2. Streamlines of the cavity vortex
    ax.streamplot(
        X, Y, u_snap, v_snap,
        color="white",
        density=1.2,
        linewidth=0.8,
        arrowsize=0.8,
        arrowstyle="->",
    )

    # 3. Particle trajectories
    # Subsample particles if there are many to keep the plot crisp
    max_plot_p = min(n_p, 80)
    for p_i in range(max_plot_p):
        ax.plot(
            traj[:, p_i, 0],
            traj[:, p_i, 1],
            color="red",
            alpha=0.6,
            linewidth=1.2,
        )
        # Mark initial position (circle) and current position (star)
        ax.plot(traj[0, p_i, 0], traj[0, p_i, 1], "o", color="yellow", markersize=3.5, alpha=0.8)
        ax.plot(traj[-1, p_i, 0], traj[-1, p_i, 1], "^", color="cyan", markersize=4.5, alpha=0.9)

    # Lid motion indicator on top wall
    ax.annotate(
        "Lid Velocity $u_{lid}(x, t) \\rightarrow$",
        xy=(0.5, 1.02),
        xycoords="axes fraction",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color="darkblue",
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=12)
    ax.set_ylabel("y", fontsize=12)
    ax.set_title(
        f"2D Lid-Driven Cavity Flow (Re={flow_data.get('reynolds', 100)}) & PTV Trajectories (t={t_snap:.2f}s)",
        fontsize=12,
        pad=15,
    )

    # Legend proxy
    ax.plot([], [], "o", color="yellow", label="Start $(t_0)$")
    ax.plot([], [], "^", color="cyan", label=f"End $(t={ptv_data['track_times'][-1]:.2f}s)$")
    ax.plot([], [], "-", color="red", label="Particle Path")
    ax.legend(loc="lower left", framealpha=0.85, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved trajectory visualization to {output_path}")


def plot_ptv_vector_comparison(
    ptv_data: Dict[str, np.ndarray],
    time_idx: int = 10,
    output_path: str = "ptv_vector_field.png",
):
    """
    Plots the discrete PTV velocity vectors (noisy measurements vs true velocities)
    at a specific camera frame time.
    """
    times = ptv_data["track_times"]
    t_frame = times[time_idx]
    mask = np.isclose(ptv_data["t"], t_frame, atol=1e-5)

    x_p = ptv_data["x"][mask]
    y_p = ptv_data["y"][mask]
    u_obs = ptv_data["u_obs"][mask]
    v_obs = ptv_data["v_obs"][mask]
    u_true = ptv_data["u_true"][mask]
    v_true = ptv_data["v_true"][mask]

    fig, ax = plt.subplots(figsize=(7, 7), dpi=150)

    # Plot true vectors as light arrows
    ax.quiver(
        x_p, y_p, u_true, v_true,
        color="royalblue",
        scale=5.0,
        width=0.004,
        label="True Velocity $(\\mathbf{u}_{true})$",
    )

    # Plot noisy measured PTV vectors
    noise_pct = ptv_data['noise_level'] * 100
    ax.quiver(
        x_p, y_p, u_obs, v_obs,
        color="crimson",
        scale=5.0,
        width=0.003,
        alpha=0.8,
        label=f"PTV Observed (noise={noise_pct:.1f}%)",
    )

    ax.scatter(x_p, y_p, s=15, color="black", zorder=3, label="Particles")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title(f"Simulated PTV Observations at Frame t = {t_frame:.2f} s", fontsize=12)
    ax.legend(loc="lower left", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved PTV vector comparison to {output_path}")


def plot_spatiotemporal_distribution(
    ptv_data: Dict[str, np.ndarray],
    output_path: str = "ptv_spatiotemporal_distribution.png",
):
    """
    Plots the distribution of PTV data points across space and time:
    (x, t) and (y, t) distributions and observation count.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)

    # 1. x vs t
    axes[0].scatter(ptv_data["x"], ptv_data["t"], c=ptv_data["u_obs"], cmap="coolwarm", s=4, alpha=0.6)
    axes[0].set_xlabel("x coordinate", fontsize=11)
    axes[0].set_ylabel("Time t (s)", fontsize=11)
    axes[0].set_title("PTV Samples: x vs t (colored by $u_{obs}$)", fontsize=11)

    # 2. y vs t
    axes[1].scatter(ptv_data["y"], ptv_data["t"], c=ptv_data["v_obs"], cmap="coolwarm", s=4, alpha=0.6)
    axes[1].set_xlabel("y coordinate", fontsize=11)
    axes[1].set_ylabel("Time t (s)", fontsize=11)
    axes[1].set_title("PTV Samples: y vs t (colored by $v_{obs}$)", fontsize=11)

    # 3. Measurement error histogram
    err_u = ptv_data["u_obs"] - ptv_data["u_true"]
    err_v = ptv_data["v_obs"] - ptv_data["v_true"]
    axes[2].hist(err_u, bins=40, alpha=0.6, label="Error in $u$", color="navy", density=True)
    axes[2].hist(err_v, bins=40, alpha=0.6, label="Error in $v$", color="darkorange", density=True)
    axes[2].set_xlabel("Measurement Error $(u_{obs} - u_{true})$", fontsize=11)
    axes[2].set_ylabel("Density", fontsize=11)
    axes[2].set_title(f"Synthetic Measurement Noise (N={len(err_u)})", fontsize=11)
    axes[2].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"Saved spatiotemporal distribution to {output_path}")
