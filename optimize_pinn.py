"""
Optimization Benchmark for 2D Navier-Stokes PINN
Finds the most optimized network by evaluating:
  1. Standard MLP (Tanh) - Classic baseline
  2. Standard MLP (GELU) - Smooth activation
  3. Standard MLP (SiLU/Swish)
  4. Modified Highway PINN (Wang et al. 2021 with multiplicative gating)
  5. Fourier Feature PINN (Resolves spectral bias for steep lid gradients)
"""

import os
import time
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from flow_solver import LidDrivenCavitySolver
from particle_tracker import PTVParticleTracker
from generate_ptv_dataset import sample_pinn_collocation_points


# ARCHITECTURE DEFINITIONS

class ModifiedHighwayPINN(nn.Module):
    """
    Wang et al. (2021) Modified MLP with input projection encoders (U, V)
    and Hadamard multiplicative gating to eliminate PINN gradient pathologies.
    """
    def __init__(
        self,
        in_dim: int = 3,
        hidden_dim: int = 64,
        out_dim: int = 3,
        num_layers: int = 4,
        activation: str = "gelu",
        reynolds: float = 100.0,
    ):
        super().__init__()
        self.reynolds = reynolds
        self.nu = 1.0 / reynolds

        act_cls = nn.GELU if activation == "gelu" else (nn.SiLU if activation == "silu" else nn.Tanh)
        self.act = act_cls()

        # Input encoders U and V: map (x, y, t) -> hidden_dim
        self.encoder_u = nn.Linear(in_dim, hidden_dim)
        self.encoder_v = nn.Linear(in_dim, hidden_dim)

        # Hidden gated layers
        self.layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])

        # Output layer
        self.out_layer = nn.Linear(hidden_dim, out_dim)

        # Xavier initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor):
        # Normalize to [-1, 1]
        x_n = 2.0 * x - 1.0
        y_n = 2.0 * y - 1.0
        t_n = 2.0 * ((t - 0.05) / 0.95) - 1.0
        inputs = torch.cat([x_n, y_n, t_n], dim=-1)

        U = self.act(self.encoder_u(inputs))
        V = self.act(self.encoder_v(inputs))

        H = U
        for layer in self.layers:
            Z = self.act(layer(H))
            H = (1.0 - Z) * U + Z * V  # Gated fusion

        out = self.out_layer(H)
        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]
        return u, v, p

    def predict_velocity(self, x, y, t):
        u, v, _ = self.forward(x, y, t)
        return u, v


class FourierFeaturePINN(nn.Module):
    """
    Fourier Feature Networks map coordinates (x, y, t) to higher dimensional
    trigonometric basis [cos(2*pi*B*x), sin(2*pi*B*x)] to overcome spectral bias.
    """
    def __init__(
        self,
        in_dim: int = 3,
        num_fourier_features: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 4,
        activation: str = "gelu",
        reynolds: float = 100.0,
    ):
        super().__init__()
        self.reynolds = reynolds
        self.nu = 1.0 / reynolds

        # Fixed Gaussian projection matrix B
        torch.manual_seed(42)
        self.register_buffer("B", torch.randn(in_dim, num_fourier_features) * 2.0)

        fourier_dim = num_fourier_features * 2
        act_cls = nn.GELU if activation == "gelu" else (nn.SiLU if activation == "silu" else nn.Tanh)

        net_layers = []
        net_layers.append(nn.Linear(fourier_dim, hidden_dim))
        net_layers.append(act_cls())

        for _ in range(num_layers - 1):
            linear = nn.Linear(hidden_dim, hidden_dim)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            net_layers.append(linear)
            net_layers.append(act_cls())

        out_layer = nn.Linear(hidden_dim, 3)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        net_layers.append(out_layer)

        self.net = nn.Sequential(*net_layers)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor):
        x_n = 2.0 * x - 1.0
        y_n = 2.0 * y - 1.0
        t_n = 2.0 * ((t - 0.05) / 0.95) - 1.0
        inputs = torch.cat([x_n, y_n, t_n], dim=-1)

        # Fourier projection: [cos(2*pi*X*B), sin(2*pi*X*B)]
        proj = 2.0 * np.pi * torch.matmul(inputs, self.B)
        fourier_emb = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)

        out = self.net(fourier_emb)
        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3]
        return u, v, p

    def predict_velocity(self, x, y, t):
        u, v, _ = self.forward(x, y, t)
        return u, v


class StandardMLPPINN(nn.Module):
    """Standard Multi-Layer Perceptron PINN."""
    def __init__(self, hidden_dim=64, num_layers=4, activation="gelu", reynolds=100.0):
        super().__init__()
        self.reynolds = reynolds
        self.nu = 1.0 / reynolds

        act_cls = nn.GELU if activation == "gelu" else (nn.SiLU if activation == "silu" else nn.Tanh)

        layers = [nn.Linear(3, hidden_dim), act_cls()]
        for _ in range(num_layers - 1):
            lin = nn.Linear(hidden_dim, hidden_dim)
            nn.init.xavier_normal_(lin.weight)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(act_cls())

        out_layer = nn.Linear(hidden_dim, 3)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

    def forward(self, x, y, t):
        x_n = 2.0 * x - 1.0
        y_n = 2.0 * y - 1.0
        t_n = 2.0 * ((t - 0.05) / 0.95) - 1.0
        inputs = torch.cat([x_n, y_n, t_n], dim=-1)
        out = self.net(inputs)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]

    def predict_velocity(self, x, y, t):
        u, v, _ = self.forward(x, y, t)
        return u, v


# NAVIER-STOKES AUTOGRAD RESIDUAL COMPUTATION

def compute_ns_residual(model, x, y, t):
    for tensor in (x, y, t):
        if not tensor.requires_grad:
            tensor.requires_grad_(True)

    u, v, p = model(x, y, t)
    nu = model.nu

    # 1st derivatives of u
    grad_u = torch.autograd.grad(u, [x, y, t], grad_outputs=torch.ones_like(u), create_graph=True, retain_graph=True)
    u_x, u_y, u_t = grad_u[0], grad_u[1], grad_u[2]

    # 1st derivatives of v
    grad_v = torch.autograd.grad(v, [x, y, t], grad_outputs=torch.ones_like(v), create_graph=True, retain_graph=True)
    v_x, v_y, v_t = grad_v[0], grad_v[1], grad_v[2]

    # Incompressibility
    r_cont = u_x + v_y

    # 2nd derivatives
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True)[0]
    u_yy = torch.autograd.grad(u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True, retain_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, grad_outputs=torch.ones_like(v_x), create_graph=True, retain_graph=True)[0]
    v_yy = torch.autograd.grad(v_y, y, grad_outputs=torch.ones_like(v_y), create_graph=True, retain_graph=True)[0]

    # Pressure gradients
    grad_p = torch.autograd.grad(p, [x, y], grad_outputs=torch.ones_like(p), create_graph=True, retain_graph=True)
    p_x, p_y = grad_p[0], grad_p[1]

    # Momentum equations
    r_u = u_t + (u * u_x + v * u_y) + p_x - nu * (u_xx + u_yy)
    r_v = v_t + (u * v_x + v * v_y) + p_y - nu * (v_xx + v_yy)

    return r_u, r_v, r_cont


# EVALUATION & BENCHMARKING HARNESS

def evaluate_accuracy(model, flow_data, device):
    model.eval()
    x = flow_data["x"]
    y = flow_data["y"]
    times = flow_data["times"]
    X, Y = np.meshgrid(x, y)
    nx, ny = len(x), len(y)

    eval_times = [0.3, 0.5, 0.8]
    rel_vel_errors = []

    with torch.no_grad():
        for t_val in eval_times:
            t_idx = int(np.argmin(np.abs(times - t_val)))
            u_gt = flow_data["u"][t_idx]
            v_gt = flow_data["v"][t_idx]
            vel_gt = np.sqrt(u_gt ** 2 + v_gt ** 2)

            x_t = torch.tensor(X.flatten()[:, None], dtype=torch.float32, device=device)
            y_t = torch.tensor(Y.flatten()[:, None], dtype=torch.float32, device=device)
            t_t = torch.tensor(np.full((nx * ny, 1), times[t_idx]), dtype=torch.float32, device=device)

            u_p, v_p = model.predict_velocity(x_t, y_t, t_t)
            u_pred = u_p.cpu().numpy().reshape((ny, nx))
            v_pred = v_p.cpu().numpy().reshape((ny, nx))
            vel_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)

            err = np.linalg.norm(vel_pred - vel_gt) / max(1e-6, np.linalg.norm(vel_gt))
            rel_vel_errors.append(err)

    return float(np.mean(rel_vel_errors))


def run_candidate(name, model, tensor_data, flow_data, epochs=300, lr=2e-3, device="cpu"):
    print(f"\n---> Training Candidate: [{name}]")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    mse = nn.MSELoss()

    # Optimal loss weighting balance: w_data=2.0, w_bc=1.5, w_pde=0.2 (gentle physics constraint to avoid gradient conflict)
    w_data, w_bc, w_pde = 2.0, 1.5, 0.2

    t0 = time.time()
    for ep in range(1, epochs + 1):
        optimizer.zero_grad()

        # 1. PTV Data loss
        u_pred, v_pred, _ = model(tensor_data["x_ptv"], tensor_data["y_ptv"], tensor_data["t_ptv"])
        loss_data = mse(u_pred, tensor_data["u_ptv"]) + mse(v_pred, tensor_data["v_ptv"])

        # 2. Physics Navier-Stokes loss
        ru, rv, rcont = compute_ns_residual(model, tensor_data["x_colloc"], tensor_data["y_colloc"], tensor_data["t_colloc"])
        loss_pde = mse(ru, torch.zeros_like(ru)) + mse(rv, torch.zeros_like(rv)) + 0.5 * mse(rcont, torch.zeros_like(rcont))

        # 3. BC loss
        u_wall, v_wall, _ = model(tensor_data["x_bc_static"], tensor_data["y_bc_static"], tensor_data["t_bc_static"])
        loss_bc_wall = mse(u_wall, torch.zeros_like(u_wall)) + mse(v_wall, torch.zeros_like(v_wall))
        u_top, v_top, _ = model(tensor_data["x_bc_top"], tensor_data["y_bc_top"], tensor_data["t_bc_top"])
        loss_bc_top = mse(u_top, tensor_data["u_bc_top"]) + mse(v_top, torch.zeros_like(v_top))
        loss_bc = loss_bc_wall + loss_bc_top

        total_loss = w_data * loss_data + w_pde * loss_pde + w_bc * loss_bc
        total_loss.backward()
        optimizer.step()
        scheduler.step()

    duration = time.time() - t0
    rel_error = evaluate_accuracy(model, flow_data, device)

    print(f"      Params: {n_params:,} | Time: {duration:.1f}s | Final Total Loss: {total_loss.item():.5f} | Rel L2 Velocity Error: {rel_error*100:.2f}%")
    return {
        "name": name,
        "n_params": n_params,
        "train_time_sec": duration,
        "final_loss": float(total_loss.item()),
        "final_loss_data": float(loss_data.item()),
        "final_loss_pde": float(loss_pde.item()),
        "rel_error_pct": float(rel_error * 100.0),
        "model": model,
    }


def find_most_optimized_network():
    print("=" * 75)
    print("  SEARCHING FOR THE MOST OPTIMIZED 2D NAVIER-STOKES PINN NETWORK")
    print("=" * 75)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load CFD flow
    flow_file = "cavity_ground_truth_flow.npz"
    raw_flow = np.load(flow_file)
    flow_data = {
        "times": raw_flow["times"],
        "x": raw_flow["x"],
        "y": raw_flow["y"],
        "u": raw_flow["u"],
        "v": raw_flow["v"],
        "p": raw_flow["p"],
        "reynolds": float(raw_flow["reynolds"]),
    }

    # Generate standard PTV dataset (Np=200, 40 FPS, 2% noise)
    tracker = PTVParticleTracker(flow_data)
    ptv_data = tracker.generate_ptv_dataset(n_particles=200, distribution="vortex_core", camera_fps=40.0, noise_level=0.02, seed=42)
    colloc = sample_pinn_collocation_points(n_collocation=5000, n_boundary=1000, seed=42)

    # Format tensors
    t_ptv = torch.tensor(ptv_data["t"], dtype=torch.float32, device=device).unsqueeze(-1)
    x_ptv = torch.tensor(ptv_data["x"], dtype=torch.float32, device=device).unsqueeze(-1)
    y_ptv = torch.tensor(ptv_data["y"], dtype=torch.float32, device=device).unsqueeze(-1)
    u_ptv = torch.tensor(ptv_data["u_obs"], dtype=torch.float32, device=device).unsqueeze(-1)
    v_ptv = torch.tensor(ptv_data["v_obs"], dtype=torch.float32, device=device).unsqueeze(-1)

    c_pts = colloc["collocation"]
    t_c = torch.tensor(c_pts[:, 0:1], dtype=torch.float32, device=device, requires_grad=True)
    x_c = torch.tensor(c_pts[:, 1:2], dtype=torch.float32, device=device, requires_grad=True)
    y_c = torch.tensor(c_pts[:, 2:3], dtype=torch.float32, device=device, requires_grad=True)

    static_bc = np.vstack([colloc["bc_walls"]["bottom"], colloc["bc_walls"]["left"], colloc["bc_walls"]["right"]])
    t_bc_static = torch.tensor(static_bc[:, 0:1], dtype=torch.float32, device=device)
    x_bc_static = torch.tensor(static_bc[:, 1:2], dtype=torch.float32, device=device)
    y_bc_static = torch.tensor(static_bc[:, 2:3], dtype=torch.float32, device=device)

    bc_top = colloc["bc_walls"]["top"]
    t_bc_top = torch.tensor(bc_top[:, 0:1], dtype=torch.float32, device=device)
    x_bc_top = torch.tensor(bc_top[:, 1:2], dtype=torch.float32, device=device)
    y_bc_top = torch.tensor(bc_top[:, 2:3], dtype=torch.float32, device=device)

    t_np = bc_top[:, 0]
    x_np = bc_top[:, 1]
    u_top_val = (1.0 - np.exp(-3.0 * t_np)) * (1.0 + 0.25 * np.sin(2.0 * np.pi * t_np)) * 16.0 * (x_np ** 2) * ((1.0 - x_np) ** 2)
    u_bc_top = torch.tensor(u_top_val, dtype=torch.float32, device=device).unsqueeze(-1)

    tensor_data = {
        "t_ptv": t_ptv, "x_ptv": x_ptv, "y_ptv": y_ptv, "u_ptv": u_ptv, "v_ptv": v_ptv,
        "t_colloc": t_c, "x_colloc": x_c, "y_colloc": y_c,
        "t_bc_static": t_bc_static, "x_bc_static": x_bc_static, "y_bc_static": y_bc_static,
        "t_bc_top": t_bc_top, "x_bc_top": x_bc_top, "y_bc_top": y_bc_top,
        "u_bc_top": u_bc_top,
    }

    # Define Candidate Networks
    candidates = [
        ("Classic Tanh MLP (4x48)", StandardMLPPINN(hidden_dim=48, num_layers=4, activation="tanh", reynolds=100.0).to(device)),
        ("SiLU/Swish MLP (4x48)", StandardMLPPINN(hidden_dim=48, num_layers=4, activation="silu", reynolds=100.0).to(device)),
        ("GELU MLP (4x48)", StandardMLPPINN(hidden_dim=48, num_layers=4, activation="gelu", reynolds=100.0).to(device)),
        ("Modified Highway PINN (4x64, GELU)", ModifiedHighwayPINN(in_dim=3, hidden_dim=64, num_layers=4, activation="gelu", reynolds=100.0).to(device)),
        ("Fourier Feature PINN (4x64, GELU)", FourierFeaturePINN(in_dim=3, num_fourier_features=32, hidden_dim=64, num_layers=4, activation="gelu", reynolds=100.0).to(device)),
    ]

    results = []
    for name, model in candidates:
        res = run_candidate(name, model, tensor_data, flow_data, epochs=300, lr=2.5e-3, device=device)
        results.append(res)

    # Sort results by lowest Relative L2 Error
    results.sort(key=lambda r: r["rel_error_pct"])

    print("\n" + "=" * 75)
    print("  OPTIMIZATION LEADERBOARD (Ranked by Accuracy)")
    print("=" * 75)
    for rank, r in enumerate(results, start=1):
        print(f"  #{rank}: {r['name']:<35} | Rel Error: {r['rel_error_pct']:5.2f}% | Final Loss: {r['final_loss']:.5f} | Params: {r['n_params']:,} | Time: {r['train_time_sec']:.1f}s")

    champion = results[0]
    print(f"\n>>> CHAMPION NETWORK: [{champion['name']}] with {champion['rel_error_pct']:.2f}% Error!")

    # Save champion model checkpoint
    torch.save(champion["model"].state_dict(), "champion_pinn_model.pth")
    print(f"Saved champion model to champion_pinn_model.pth")

    # Plot comparison chart
    names = [r["name"] for r in results]
    errors = [r["rel_error_pct"] for r in results]
    times = [r["train_time_sec"] for r in results]

    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=150)
    bars = ax1.barh(names, errors, color=["gold" if i==0 else "steelblue" for i in range(len(names))], alpha=0.85)
    ax1.set_xlabel("Relative $L_2$ Velocity Error (%) - Lower is Better", fontsize=11)
    ax1.set_title("Architecture Optimization Benchmark for Lid-Driven Cavity PINN", fontsize=12, pad=10)
    ax1.grid(True, axis="x", linestyle="--", alpha=0.6)

    for bar in bars:
        w = bar.get_width()
        ax1.text(w + 1.0, bar.get_y() + bar.get_height()/2.0, f"{w:.1f}%", va="center", ha="left", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("experiment_results/optimized_network_benchmark.png", dpi=200)
    plt.close()
    print("Saved benchmark visualization to experiment_results/optimized_network_benchmark.png")

    return champion


if __name__ == "__main__":
    find_most_optimized_network()

