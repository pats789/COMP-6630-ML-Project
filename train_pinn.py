"""
Training Pipeline for 2D Time-Dependent Navier-Stokes PINN with PTV Data Loss
Loads synthetic PTV dataset, computes data loss + Navier-Stokes physics residuals,
trains the neural network using Adam + L-BFGS, and evaluates against ground truth CFD.
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from typing import Dict, Tuple

from pinn_model import NavierStokesPINN


def load_dataset(npz_path: str = "ptv_pinn_dataset.npz", device: torch.device = torch.device("cpu")) -> Dict[str, torch.Tensor]:
    """
    Loads PTV dataset and collocation points, converting them to PyTorch tensors.
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Dataset '{npz_path}' not found! Run generate_ptv_dataset.py first.")

    raw = np.load(npz_path)

    # 1. PTV Observation Data Points (for Data Loss)
    t_ptv = torch.tensor(raw["t_ptv"], dtype=torch.float32, device=device).unsqueeze(-1)
    x_ptv = torch.tensor(raw["x_ptv"], dtype=torch.float32, device=device).unsqueeze(-1)
    y_ptv = torch.tensor(raw["y_ptv"], dtype=torch.float32, device=device).unsqueeze(-1)
    u_ptv = torch.tensor(raw["u_ptv"], dtype=torch.float32, device=device).unsqueeze(-1)
    v_ptv = torch.tensor(raw["v_ptv"], dtype=torch.float32, device=device).unsqueeze(-1)

    # 2. Interior Collocation Points (for Physics Navier-Stokes Loss)
    colloc = raw["collocation_points"]  # (N_c, 3): [t, x, y]
    t_colloc = torch.tensor(colloc[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    x_colloc = torch.tensor(colloc[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    y_colloc = torch.tensor(colloc[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)

    # 3. Boundary Condition Points (Walls & Moving Lid)
    bc_bot = raw["bc_bottom"]   # [t, x, y] at y = 0 (no slip: u=0, v=0)
    bc_lft = raw["bc_left"]     # [t, x, y] at x = 0 (no slip: u=0, v=0)
    bc_rgt = raw["bc_right"]    # [t, x, y] at x = 1 (no slip: u=0, v=0)
    bc_top = raw["bc_top"]      # [t, x, y] at y = 1 (moving lid: u=u_lid, v=0)

    # Combine static no-slip walls (bottom, left, right)
    static_bc = np.vstack([bc_bot, bc_lft, bc_rgt])
    t_bc_static = torch.tensor(static_bc[:, 0:1], dtype=torch.float32, device=device)
    x_bc_static = torch.tensor(static_bc[:, 1:2], dtype=torch.float32, device=device)
    y_bc_static = torch.tensor(static_bc[:, 2:3], dtype=torch.float32, device=device)

    # Top moving lid
    t_bc_top = torch.tensor(bc_top[:, 0:1], dtype=torch.float32, device=device)
    x_bc_top = torch.tensor(bc_top[:, 1:2], dtype=torch.float32, device=device)
    y_bc_top = torch.tensor(bc_top[:, 2:3], dtype=torch.float32, device=device)

    # Calculate exact top lid velocity: u_lid(x, t) = (1 - exp(-3t))*(1 + 0.25*sin(2*pi*t))*16*x^2*(1-x)^2
    t_np = bc_top[:, 0]
    x_np = bc_top[:, 1]
    u_top_val = (1.0 - np.exp(-3.0 * t_np)) * (1.0 + 0.25 * np.sin(2.0 * np.pi * t_np)) * 16.0 * (x_np ** 2) * ((1.0 - x_np) ** 2)
    u_bc_top = torch.tensor(u_top_val, dtype=torch.float32, device=device).unsqueeze(-1)

    reynolds = float(raw["reynolds"])

    return {
        # PTV data
        "t_ptv": t_ptv,
        "x_ptv": x_ptv,
        "y_ptv": y_ptv,
        "u_ptv": u_ptv,
        "v_ptv": v_ptv,
        # Collocation
        "t_colloc": t_colloc,
        "x_colloc": x_colloc,
        "y_colloc": y_colloc,
        # BCs
        "t_bc_static": t_bc_static,
        "x_bc_static": x_bc_static,
        "y_bc_static": y_bc_static,
        "t_bc_top": t_bc_top,
        "x_bc_top": x_bc_top,
        "y_bc_top": y_bc_top,
        "u_bc_top": u_bc_top,
        # Params
        "reynolds": reynolds,
        "t_min": float(t_ptv.min().item()),
        "t_max": float(t_ptv.max().item()),
    }


def compute_pinn_loss(
    model: NavierStokesPINN,
    data: Dict[str, torch.Tensor],
    weights: Dict[str, float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes total composite PINN loss:
        L_total = w_data * L_data + w_pde * L_pde + w_bc * L_bc
    """
    if weights is None:
        weights = {"data": 1.0, "pde": 1.0, "bc": 1.0}

    mse = nn.MSELoss()

    # 1. PTV Data Loss: ||u_pred(x, y, t) - u_obs||^2
    u_ptv_pred, v_ptv_pred, _ = model(data["x_ptv"], data["y_ptv"], data["t_ptv"])
    loss_u_data = mse(u_ptv_pred, data["u_ptv"])
    loss_v_data = mse(v_ptv_pred, data["v_ptv"])
    loss_data = loss_u_data + loss_v_data

    # 2. Physics Loss (Navier-Stokes Residuals at Collocation Points)
    pde_res = model.compute_navier_stokes_residuals(
        data["x_colloc"], data["y_colloc"], data["t_colloc"]
    )
    if model.include_pressure:
        loss_pde_u = mse(pde_res["r_u"], torch.zeros_like(pde_res["r_u"]))
        loss_pde_v = mse(pde_res["r_v"], torch.zeros_like(pde_res["r_v"]))
        loss_pde_cont = mse(pde_res["r_cont"], torch.zeros_like(pde_res["r_cont"]))
        loss_pde = loss_pde_u + loss_pde_v + 0.5 * loss_pde_cont
    else:
        loss_pde_vort = mse(pde_res["r_vort"], torch.zeros_like(pde_res["r_vort"]))
        loss_pde_cont = mse(pde_res["r_cont"], torch.zeros_like(pde_res["r_cont"]))
        loss_pde = loss_pde_vort + 0.5 * loss_pde_cont

    # 3. Boundary Condition Loss
    # Static walls (bottom, left, right): u = 0, v = 0
    u_wall, v_wall, _ = model(data["x_bc_static"], data["y_bc_static"], data["t_bc_static"])
    loss_bc_static = mse(u_wall, torch.zeros_like(u_wall)) + mse(v_wall, torch.zeros_like(v_wall))

    # Top moving lid: u = u_lid, v = 0
    u_top, v_top, _ = model(data["x_bc_top"], data["y_bc_top"], data["t_bc_top"])
    loss_bc_top = mse(u_top, data["u_bc_top"]) + mse(v_top, torch.zeros_like(v_top))

    loss_bc = loss_bc_static + loss_bc_top

    # Total weighted loss
    total_loss = (
        weights["data"] * loss_data +
        weights["pde"] * loss_pde +
        weights["bc"] * loss_bc
    )

    metrics = {
        "loss_total": total_loss.item(),
        "loss_data": loss_data.item(),
        "loss_pde": loss_pde.item(),
        "loss_bc": loss_bc.item(),
    }
    return total_loss, metrics


def train_pinn(
    dataset_path: str = "ptv_pinn_dataset.npz",
    epochs_adam: int = 1500,
    epochs_lbfgs: int = 0,
    lr: float = 1e-3,
    hidden_layers: Tuple[int, ...] = (3, 64, 64, 64, 64, 64, 2),
    include_pressure: bool = True,
    activation: str = "tanh",
    device_name: str = "auto",
    save_model_path: str = "pinn_cavity_model.pth",
):
    """
    Orchestrates PINN model setup, dataset loading, and multi-stage optimization.
    """
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print("=" * 70)
    print("  TRAINING 2D TIME-DEPENDENT NAVIER-STOKES PINN WITH PTV DATA")
    print("=" * 70)
    print(f"Device: {device}")

    # 1. Load data
    data = load_dataset(dataset_path, device=device)
    print(f"Loaded {data['t_ptv'].shape[0]} PTV observations.")
    print(f"Loaded {data['t_colloc'].shape[0]} Interior Collocation points.")
    print(f"Reynolds number: Re = {data['reynolds']}")

    # 2. Instantiate Model
    model = NavierStokesPINN(
        layers=hidden_layers,
        activation=activation,
        reynolds=data["reynolds"],
        include_pressure=include_pressure,
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
        t_bounds=(data["t_min"], data["t_max"]),
    ).to(device)

    mode_str = "Primitive (u, v, p)" if include_pressure else "Vorticity-Transport (u, v)"
    print(f"Model formulation: {mode_str}")
    print(f"Network architecture: {hidden_layers} with {activation} activations.")

    # 3. Optimization Setup
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_adam, T_max=epochs_adam, eta_min=1e-5)

    history = {"epoch": [], "loss_total": [], "loss_data": [], "loss_pde": [], "loss_bc": []}

    # Dynamic loss balancing weights
    weights = {"data": 2.0, "pde": 1.0, "bc": 1.5}

    print(f"\n[Stage 1] Training with Adam ({epochs_adam} epochs, initial lr={lr}):")
    t0 = time.time()

    for epoch in range(1, epochs_adam + 1):
        optimizer_adam.zero_grad()
        loss, metrics = compute_pinn_loss(model, data, weights=weights)
        loss.backward()
        optimizer_adam.step()
        scheduler.step()

        if epoch % 100 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:5d}/{epochs_adam:5d} | "
                f"Total: {metrics['loss_total']:.5e} | "
                f"Data: {metrics['loss_data']:.5e} | "
                f"PDE: {metrics['loss_pde']:.5e} | "
                f"BC: {metrics['loss_bc']:.5e} | "
                f"Elapsed: {time.time()-t0:.1f}s"
            )

        if epoch % 10 == 0 or epoch == 1:
            history["epoch"].append(epoch)
            history["loss_total"].append(metrics["loss_total"])
            history["loss_data"].append(metrics["loss_data"])
            history["loss_pde"].append(metrics["loss_pde"])
            history["loss_bc"].append(metrics["loss_bc"])

    # Optional Stage 2: L-BFGS for second-order precision
    if epochs_lbfgs > 0:
        print(f"\n[Stage 2] Fine-tuning with L-BFGS ({epochs_lbfgs} iterations):")
        optimizer_lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=epochs_lbfgs,
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        step = [0]
        def closure():
            optimizer_lbfgs.zero_grad()
            l_val, m_val = compute_pinn_loss(model, data, weights=weights)
            l_val.backward()
            step[0] += 1
            if step[0] % 50 == 0:
                print(f"  L-BFGS iter {step[0]}: Total Loss = {m_val['loss_total']:.5e}")
            return l_val

        optimizer_lbfgs.step(closure)

    train_time = time.time() - t0
    print(f"\nTraining completed in {train_time:.1f} seconds!")

    # Save model checkpoint
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "layers": hidden_layers,
            "reynolds": data["reynolds"],
            "include_pressure": include_pressure,
            "t_min": data["t_min"],
            "t_max": data["t_max"],
            "history": history,
        },
        save_model_path,
    )
    print(f"Saved trained PINN model checkpoint to {save_model_path}")

    # Plot training loss convergence
    plt.figure(figsize=(8, 5), dpi=150)
    plt.semilogy(history["epoch"], history["loss_total"], "k-", label="Total Loss", linewidth=1.8)
    plt.semilogy(history["epoch"], history["loss_data"], "b--", label="Data Loss (PTV)", linewidth=1.4)
    plt.semilogy(history["epoch"], history["loss_pde"], "r-.", label="Physics Loss (Navier-Stokes)", linewidth=1.4)
    plt.semilogy(history["epoch"], history["loss_bc"], "g:", label="Boundary Loss", linewidth=1.4)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Loss", fontsize=11)
    plt.title("2D Cavity Flow PINN Training Convergence", fontsize=12)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("pinn_training_loss.png", dpi=200)
    plt.close()
    print("Saved training loss history to pinn_training_loss.png")

    return model, history


def evaluate_against_ground_truth(
    model: NavierStokesPINN,
    ground_truth_path: str = "cavity_ground_truth_flow.npz",
    t_eval: float = 0.5,
    output_plot: str = "pinn_vs_ground_truth.png",
):
    """
    Evaluates trained PINN velocity predictions against CFD ground truth on the full grid
    and computes relative L2 errors.
    """
    if not os.path.exists(ground_truth_path):
        print(f"Ground truth file '{ground_truth_path}' not found. Skipping evaluation.")
        return

    gt = np.load(ground_truth_path)
    times = gt["times"]
    x = gt["x"]
    y = gt["y"]

    # Find closest time snapshot
    t_idx = int(np.argmin(np.abs(times - t_eval)))
    t_actual = times[t_idx]
    u_gt = gt["u"][t_idx]  # (Ny, Nx)
    v_gt = gt["v"][t_idx]

    X, Y = np.meshgrid(x, y)
    nx, ny = len(x), len(y)

    # Prepare inputs for model
    x_flat = torch.tensor(X.flatten()[:, None], dtype=torch.float32)
    y_flat = torch.tensor(Y.flatten()[:, None], dtype=torch.float32)
    t_flat = torch.tensor(np.full((nx * ny, 1), t_actual), dtype=torch.float32)

    model.eval()
    with torch.no_grad():
        u_pred, v_pred = model.predict_velocity(x_flat, y_flat, t_flat)

    u_pred_2d = u_pred.cpu().numpy().reshape((ny, nx))
    v_pred_2d = v_pred.cpu().numpy().reshape((ny, nx))

    # Compute Relative L2 Errors
    eps_u = np.linalg.norm(u_pred_2d - u_gt) / np.linalg.norm(u_gt)
    eps_v = np.linalg.norm(v_pred_2d - v_gt) / np.linalg.norm(v_gt)
    print(f"\n[Validation at t = {t_actual:.2f}s]")
    print(f"  Relative L2 error in u: {eps_u * 100:.2f}%")
    print(f"  Relative L2 error in v: {eps_v * 100:.2f}%")

    # Plot Comparison Multi-Panel
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), dpi=150)

    # Row 1: u velocity (Ground Truth, PINN, Absolute Error)
    im0 = axes[0, 0].contourf(X, Y, u_gt, levels=40, cmap="jet")
    axes[0, 0].set_title(f"Ground Truth $u$ (t={t_actual:.2f}s)", fontsize=11)
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].contourf(X, Y, u_pred_2d, levels=40, cmap="jet")
    axes[0, 1].set_title(f"PINN Predicted $u$", fontsize=11)
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    err_u = np.abs(u_pred_2d - u_gt)
    im2 = axes[0, 2].contourf(X, Y, err_u, levels=40, cmap="inferno")
    axes[0, 2].set_title(f"Absolute Error $|u_{{pred}} - u_{{true}}|$", fontsize=11)
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046)

    # Row 2: v velocity (Ground Truth, PINN, Absolute Error)
    im3 = axes[1, 0].contourf(X, Y, v_gt, levels=40, cmap="jet")
    axes[1, 0].set_title(f"Ground Truth $v$ (t={t_actual:.2f}s)", fontsize=11)
    fig.colorbar(im3, ax=axes[1, 0], fraction=0.046)

    im4 = axes[1, 1].contourf(X, Y, v_pred_2d, levels=40, cmap="jet")
    axes[1, 1].set_title(f"PINN Predicted $v$", fontsize=11)
    fig.colorbar(im4, ax=axes[1, 1], fraction=0.046)

    err_v = np.abs(v_pred_2d - v_gt)
    im5 = axes[1, 2].contourf(X, Y, err_v, levels=40, cmap="inferno")
    axes[1, 2].set_title(f"Absolute Error $|v_{{pred}} - v_{{true}}|$", fontsize=11)
    fig.colorbar(im5, ax=axes[1, 2], fraction=0.046)

    for ax in axes.flatten():
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    plt.tight_layout()
    plt.savefig(output_plot, dpi=200)
    plt.close()
    print(f"Saved validation comparison plot to {output_plot}")


if __name__ == "__main__":
    trained_model, _ = train_pinn(
        dataset_path="ptv_pinn_dataset.npz",
        epochs_adam=1200,
        epochs_lbfgs=0,
        lr=1e-3,
        include_pressure=True,
    )
    evaluate_against_ground_truth(
        trained_model,
        ground_truth_path="cavity_ground_truth_flow.npz",
        t_eval=0.5,
        output_plot="pinn_vs_ground_truth.png",
    )

