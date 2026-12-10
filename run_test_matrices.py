"""
Test Matrices for 2D Lid-Driven Cavity PINN with PTV Data
Defines and executes two systematic experimental benchmarks:
  Matrix 1: Sensitivity to PTV data noise levels (sigma in [0%, 1%, 2%, 5%, 10%]).
  Matrix 2: Sensitivity to MODEL HYPERPARAMETERS with constant noise (sigma = 2%):
            (A) Network Architecture (Depth & Width: 3x32, 4x48, 6x64, 4x128)
            (B) Activation Functions ('tanh', 'silu', 'gelu')
            (C) Physics Loss Weighting (w_pde in [0.1, 1.0, 5.0])
            (D) Learning Rate (lr in [5e-4, 1.5e-3, 5e-3])
"""

import os
import time
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch

from flow_solver import LidDrivenCavitySolver
from particle_tracker import PTVParticleTracker
from generate_ptv_dataset import sample_pinn_collocation_points
from pinn_model import NavierStokesPINN
from train_pinn import compute_pinn_loss


class PINNExperimentRunner:
    """
    Manages execution, logging, and evaluation of parameter sweep experiments.
    """

    def __init__(
        self,
        cfd_cache_file: str = "cavity_ground_truth_flow.npz",
        output_dir: str = "experiment_results",
        device: str = "auto",
    ):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Ensure Ground Truth CFD Flow is available
        self.cfd_file = cfd_cache_file
        self.flow_data = self._get_or_compute_cfd_flow()

    def _get_or_compute_cfd_flow(self) -> dict:
        """Loads cached CFD simulation or solves it if not present."""
        if os.path.exists(self.cfd_file):
            print(f"[Setup] Loading cached CFD ground truth flow from {self.cfd_file}")
            raw = np.load(self.cfd_file)
            return {
                "times": raw["times"],
                "x": raw["x"],
                "y": raw["y"],
                "u": raw["u"],
                "v": raw["v"],
                "p": raw["p"],
                "reynolds": float(raw["reynolds"]),
            }
        else:
            print("[Setup] Generating new 2D Navier-Stokes DNS flow field...")
            solver = LidDrivenCavitySolver(nx=65, ny=65, reynolds=100.0, dt=0.002)
            data = solver.simulate(t_total=1.0, save_interval=0.01)
            np.savez_compressed(
                self.cfd_file,
                times=data["times"],
                x=data["x"],
                y=data["y"],
                u=data["u"],
                v=data["v"],
                p=data["p"],
                reynolds=data["reynolds"],
            )
            return data

    def run_single_trial(
        self,
        exp_id: str,
        # Data settings
        n_particles: int = 200,
        distribution: str = "vortex_core",
        camera_fps: float = 40.0,
        noise_level: float = 0.02,
        n_collocation: int = 5000,
        n_boundary: int = 1000,
        # Model hyperparameters
        hidden_layers: tuple = (3, 48, 48, 48, 48, 2),
        activation: str = "tanh",
        loss_weights: dict = None,
        lr: float = 1.5e-3,
        epochs: int = 600,
        include_pressure: bool = True,
        seed: int = 42,
    ) -> dict:
        """
        Runs an end-to-end experiment:
          1. Generates synthetic PTV data
          2. Samples collocation & boundary points
          3. Initializes model with specific hyperparameters
          4. Trains PINN
          5. Evaluates relative L2 reconstruction errors against DNS ground truth
        """
        if loss_weights is None:
            loss_weights = {"data": 2.0, "pde": 1.0, "bc": 1.5}

        t_start_trial = time.time()
        arch_str = f"{len(hidden_layers)-2}x{hidden_layers[1]}"
        print(
            f"\n---> Trial [{exp_id}] | Arch: {arch_str}, Act: {activation}, "
            f"w_pde: {loss_weights.get('pde', 1.0)}, lr: {lr:.1e}, Noise: {noise_level*100:.1f}%"
        )

        # 1. Generate PTV observations
        tracker = PTVParticleTracker(self.flow_data)
        ptv_data = tracker.generate_ptv_dataset(
            n_particles=n_particles,
            distribution=distribution,
            camera_fps=camera_fps,
            t_start=0.05,
            t_end=1.0,
            noise_level=noise_level,
            seed=seed,
        )
        n_ptv_points = len(ptv_data["t"])

        # 2. Sample collocation and boundary points
        colloc = sample_pinn_collocation_points(
            n_collocation=n_collocation,
            n_boundary=n_boundary,
            t_span=(0.05, 1.0),
            bounds=(0.0, 1.0, 0.0, 1.0),
            seed=seed,
        )

        # 3. Format PyTorch tensors
        dev = self.device
        t_ptv = torch.tensor(ptv_data["t"], dtype=torch.float32, device=dev).unsqueeze(-1)
        x_ptv = torch.tensor(ptv_data["x"], dtype=torch.float32, device=dev).unsqueeze(-1)
        y_ptv = torch.tensor(ptv_data["y"], dtype=torch.float32, device=dev).unsqueeze(-1)
        u_ptv = torch.tensor(ptv_data["u_obs"], dtype=torch.float32, device=dev).unsqueeze(-1)
        v_ptv = torch.tensor(ptv_data["v_obs"], dtype=torch.float32, device=dev).unsqueeze(-1)

        c_pts = colloc["collocation"]
        t_c = torch.tensor(c_pts[:, 0:1], dtype=torch.float32, device=dev, requires_grad=True)
        x_c = torch.tensor(c_pts[:, 1:2], dtype=torch.float32, device=dev, requires_grad=True)
        y_c = torch.tensor(c_pts[:, 2:3], dtype=torch.float32, device=dev, requires_grad=True)

        static_bc = np.vstack([colloc["bc_walls"]["bottom"], colloc["bc_walls"]["left"], colloc["bc_walls"]["right"]])
        t_bc_static = torch.tensor(static_bc[:, 0:1], dtype=torch.float32, device=dev)
        x_bc_static = torch.tensor(static_bc[:, 1:2], dtype=torch.float32, device=dev)
        y_bc_static = torch.tensor(static_bc[:, 2:3], dtype=torch.float32, device=dev)

        bc_top = colloc["bc_walls"]["top"]
        t_bc_top = torch.tensor(bc_top[:, 0:1], dtype=torch.float32, device=dev)
        x_bc_top = torch.tensor(bc_top[:, 1:2], dtype=torch.float32, device=dev)
        y_bc_top = torch.tensor(bc_top[:, 2:3], dtype=torch.float32, device=dev)

        t_np = bc_top[:, 0]
        x_np = bc_top[:, 1]
        u_top_val = (1.0 - np.exp(-3.0 * t_np)) * (1.0 + 0.25 * np.sin(2.0 * np.pi * t_np)) * 16.0 * (x_np ** 2) * ((1.0 - x_np) ** 2)
        u_bc_top = torch.tensor(u_top_val, dtype=torch.float32, device=dev).unsqueeze(-1)

        tensor_data = {
            "t_ptv": t_ptv,
            "x_ptv": x_ptv,
            "y_ptv": y_ptv,
            "u_ptv": u_ptv,
            "v_ptv": v_ptv,
            "t_colloc": t_c,
            "x_colloc": x_c,
            "y_colloc": y_c,
            "t_bc_static": t_bc_static,
            "x_bc_static": x_bc_static,
            "y_bc_static": y_bc_static,
            "t_bc_top": t_bc_top,
            "x_bc_top": x_bc_top,
            "y_bc_top": y_bc_top,
            "u_bc_top": u_bc_top,
            "reynolds": self.flow_data["reynolds"],
        }

        # 4. Instantiate Model
        torch.manual_seed(seed)
        model = NavierStokesPINN(
            layers=hidden_layers,
            activation=activation,
            reynolds=self.flow_data["reynolds"],
            include_pressure=include_pressure,
            x_bounds=(0.0, 1.0),
            y_bounds=(0.0, 1.0),
            t_bounds=(0.05, 1.0),
        ).to(dev)

        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        # 5. Train PINN
        for ep in range(1, epochs + 1):
            optimizer.zero_grad()
            loss, metrics = compute_pinn_loss(model, tensor_data, weights=loss_weights)
            loss.backward()
            optimizer.step()
            scheduler.step()

        train_duration = time.time() - t_start_trial

        # 6. Evaluation against Ground Truth Flow at multiple test snapshots
        l2_errors = self._evaluate_model(model, eval_times=[0.3, 0.5, 0.8])

        result = {
            "exp_id": exp_id,
            "arch": arch_str,
            "depth": len(hidden_layers) - 2,
            "width": hidden_layers[1],
            "n_params": n_params,
            "activation": activation,
            "w_pde": loss_weights.get("pde", 1.0),
            "w_data": loss_weights.get("data", 2.0),
            "lr": lr,
            "noise_level": noise_level,
            "n_particles": n_particles,
            "epochs": epochs,
            "final_loss_total": metrics["loss_total"],
            "final_loss_data": metrics["loss_data"],
            "final_loss_pde": metrics["loss_pde"],
            "final_loss_bc": metrics["loss_bc"],
            "rel_l2_u": l2_errors["rel_l2_u"],
            "rel_l2_v": l2_errors["rel_l2_v"],
            "rel_l2_vel": l2_errors["rel_l2_vel"],
            "train_time_sec": train_duration,
        }

        print(
            f"      Done in {train_duration:.1f}s | Params: {n_params} | "
            f"Rel L2 Error Vel: {l2_errors['rel_l2_vel']*100:.2f}% "
            f"(u: {l2_errors['rel_l2_u']*100:.2f}%, v: {l2_errors['rel_l2_v']*100:.2f}%)"
        )
        return result

    def _evaluate_model(self, model: NavierStokesPINN, eval_times: list) -> dict:
        """Computes mean relative L2 error across designated time snapshots."""
        model.eval()
        x = self.flow_data["x"]
        y = self.flow_data["y"]
        times = self.flow_data["times"]
        X, Y = np.meshgrid(x, y)
        nx, ny = len(x), len(y)

        rel_u_list = []
        rel_v_list = []
        rel_vel_list = []

        with torch.no_grad():
            for t_val in eval_times:
                t_idx = int(np.argmin(np.abs(times - t_val)))
                u_gt = self.flow_data["u"][t_idx]
                v_gt = self.flow_data["v"][t_idx]
                vel_gt = np.sqrt(u_gt ** 2 + v_gt ** 2)

                x_t = torch.tensor(X.flatten()[:, None], dtype=torch.float32, device=self.device)
                y_t = torch.tensor(Y.flatten()[:, None], dtype=torch.float32, device=self.device)
                t_t = torch.tensor(np.full((nx * ny, 1), times[t_idx]), dtype=torch.float32, device=self.device)

                u_p, v_p = model.predict_velocity(x_t, y_t, t_t)
                u_pred = u_p.cpu().numpy().reshape((ny, nx))
                v_pred = v_p.cpu().numpy().reshape((ny, nx))
                vel_pred = np.sqrt(u_pred ** 2 + v_pred ** 2)

                err_u = np.linalg.norm(u_pred - u_gt) / max(1e-6, np.linalg.norm(u_gt))
                err_v = np.linalg.norm(v_pred - v_gt) / max(1e-6, np.linalg.norm(v_gt))
                err_vel = np.linalg.norm(vel_pred - vel_gt) / max(1e-6, np.linalg.norm(vel_gt))

                rel_u_list.append(err_u)
                rel_v_list.append(err_v)
                rel_vel_list.append(err_vel)

        return {
            "rel_l2_u": float(np.mean(rel_u_list)),
            "rel_l2_v": float(np.mean(rel_v_list)),
            "rel_l2_vel": float(np.mean(rel_vel_list)),
        }


# MATRIX 1: DATA NOISE SENSITIVITY TEST MATRIX
def run_matrix_1_noise_sweep(runner: PINNExperimentRunner, epochs: int = 500) -> str:
    """
    Test Matrix 1:
      Investigates PINN robustness and physics-regularized denoising capability
      across varying PTV measurement noise levels with constant model & data hyperparameters:
        Noise levels (sigma): [0%, 1%, 2%, 5%, 10%]
        Constant settings: Np = 200, FPS = 40, arch = 4x48, act = 'tanh'
    """
    print("\n" + "=" * 75)
    print("  RUNNING TEST MATRIX 1: PTV DATA NOISE LEVEL SENSITIVITY")
    print("=" * 75)

    noise_levels = [0.00, 0.01, 0.02, 0.05, 0.10]
    results = []

    for noise in noise_levels:
        exp_id = f"M1_noise_{int(noise*100):02d}pct"
        res = runner.run_single_trial(
            exp_id=exp_id,
            noise_level=noise,
            n_particles=200,
            camera_fps=40.0,
            distribution="vortex_core",
            hidden_layers=(3, 48, 48, 48, 48, 2),
            activation="tanh",
            epochs=epochs,
        )
        results.append(res)

    output_csv = os.path.join(runner.output_dir, "matrix1_noise_results.csv")
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[Matrix 1 Completed] Saved results table to {output_csv}")
    return output_csv


# MATRIX 2: MODEL HYPERPARAMETERS SENSITIVITY TEST MATRIX (CONSTANT NOISE)
def run_matrix_2_model_hyperparams_sweep(runner: PINNExperimentRunner, epochs: int = 500) -> str:
    """
    Test Matrix 2:
      Investigates the effect of MODEL HYPERPARAMETERS under CONSTANT noise (sigma = 2%):
        (A) Network Capacity (Depth & Width: 3x32, 4x48, 6x64, 4x128)
        (B) Activation Function ('tanh', 'silu', 'gelu')
        (C) Physics Loss Weight Ratio w_pde (0.1, 1.0, 5.0)
        (D) Initial Learning Rate lr (5e-4, 1.5e-3, 5e-3)
    """
    print("\n" + "=" * 75)
    print("  RUNNING TEST MATRIX 2: MODEL HYPERPARAMETERS (CONSTANT NOISE sigma=2%)")
    print("=" * 75)

    FIXED_NOISE = 0.02
    results = []

    # 2A: Network Capacity (Depth & Width)
    architectures = [
        ("3x32", (3, 32, 32, 32, 2)),
        ("4x48", (3, 48, 48, 48, 48, 2)),          # baseline
        ("6x64", (3, 64, 64, 64, 64, 64, 64, 2)),  # deep
        ("4x128", (3, 128, 128, 128, 128, 2)),     # wide
    ]
    for tag, arch in architectures:
        exp_id = f"M2A_arch_{tag}"
        res = runner.run_single_trial(
            exp_id=exp_id,
            noise_level=FIXED_NOISE,
            hidden_layers=arch,
            activation="tanh",
            loss_weights={"data": 2.0, "pde": 1.0, "bc": 1.5},
            lr=1.5e-3,
            epochs=epochs,
        )
        results.append(res)

    # 2B: Activation Functions (tanh vs silu vs gelu)
    activations = ["silu", "gelu"]  # 'tanh' is already in 2A (4x48)
    for act in activations:
        exp_id = f"M2B_act_{act}"
        res = runner.run_single_trial(
            exp_id=exp_id,
            noise_level=FIXED_NOISE,
            hidden_layers=(3, 48, 48, 48, 48, 2),
            activation=act,
            loss_weights={"data": 2.0, "pde": 1.0, "bc": 1.5},
            lr=1.5e-3,
            epochs=epochs,
        )
        results.append(res)

    # 2C: Physics Loss Weighting w_pde (Data-dominated vs Physics-dominated)
    pde_weights = [0.1, 5.0]  # 1.0 already tested in 2A
    for wp in pde_weights:
        exp_id = f"M2C_wpde_{wp:.1f}"
        res = runner.run_single_trial(
            exp_id=exp_id,
            noise_level=FIXED_NOISE,
            hidden_layers=(3, 48, 48, 48, 48, 2),
            activation="tanh",
            loss_weights={"data": 2.0, "pde": wp, "bc": 1.5},
            lr=1.5e-3,
            epochs=epochs,
        )
        results.append(res)

    # 2D: Learning Rate Sensitivity
    learning_rates = [5e-4, 5e-3]  # 1.5e-3 already tested in 2A
    for lr_val in learning_rates:
        exp_id = f"M2D_lr_{lr_val:.0e}"
        res = runner.run_single_trial(
            exp_id=exp_id,
            noise_level=FIXED_NOISE,
            hidden_layers=(3, 48, 48, 48, 48, 2),
            activation="tanh",
            loss_weights={"data": 2.0, "pde": 1.0, "bc": 1.5},
            lr=lr_val,
            epochs=epochs,
        )
        results.append(res)

    output_csv = os.path.join(runner.output_dir, "matrix2_model_hyperparams_results.csv")
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[Matrix 2 Completed] Saved results table to {output_csv}")
    return output_csv


def main():
    runner = PINNExperimentRunner(output_dir="experiment_results")
    # Execute Matrix 1 (Data Noise sweep)
    run_matrix_1_noise_sweep(runner, epochs=450)
    # Execute Matrix 2 (Model Hyperparameters sweep)
    run_matrix_2_model_hyperparams_sweep(runner, epochs=450)


if __name__ == "__main__":
    main()
