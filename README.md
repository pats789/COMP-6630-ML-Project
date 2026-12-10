# Physics-Informed Neural Networks for Particle Image Velocimetry: ML-Based Flow Field Reconstruction and Prediction

This repository contains the simulation, synthetic Particle Tracking Velocimetry (PTV) generation, Physics-Informed Neural Network (PINN) training, and evaluation scripts for reconstructing 2D unsteady lid-driven cavity flow ($Re = 100$) from sparse, noisy particle measurements.

## Overview

- **Ground-Truth CFD (`flow_solver.py`):** Solves the 2D incompressible unsteady Navier--Stokes equations on $\Omega = [0, 1] \times [0, 1]$ over $t \in [0, 1]\text{ s}$ ($65 \times 65$ grid, $\Delta t = 0.002\text{ s}$) using Chorin's projection method and a sparse LU Poisson pressure solver.
- **Synthetic PTV (`particle_tracker.py`, `generate_ptv_dataset.py`):** Advects $200$ tracer particles (`vortex_core` seeding: $70\%$ vortex core, $30\%$ diffuse) via RK4 integration, samples at $40\text{ Hz}$ ($37$ frames in the long-run study: $7{,}400$ training readings; $39$ frames / $7{,}800$ in Matrices 1--2), and adds Gaussian velocity noise ($\sigma = 2\%$ default).
- **PINN Models (`pinn_model.py`, `optimize_pinn.py`):** Maps $(x, y, t) \to (u, v, p)$ and minimizes $\mathcal{L}_{\text{total}} = w_{\text{data}}\mathcal{L}_{\text{data}} + w_{\text{pde}}\mathcal{L}_{\text{pde}} + w_{\text{bc}}\mathcal{L}_{\text{bc}}$ using `torch.autograd.grad` for the Navier--Stokes residuals.

## Repository Structure

| File / Folder | Description |
|---|---|
| [`flow_solver.py`](./flow_solver.py) | 2D unsteady Navier--Stokes projection solver ($Re = 100$) |
| [`particle_tracker.py`](./particle_tracker.py) | RK4 particle advection and Gaussian noise simulator |
| [`generate_ptv_dataset.py`](./generate_ptv_dataset.py) | Generates CFD ground truth, PTV dataset, and collocation/BC points |
| [`visualize_ptv.py`](./visualize_ptv.py) | Diagnostic plots for trajectories and PTV vector fields |
| [`pinn_model.py`](./pinn_model.py) | PyTorch PINN architecture and autograd Navier--Stokes residual loss |
| [`train_pinn.py`](./train_pinn.py) | Baseline PINN training and evaluation pipeline |
| [`run_test_matrices.py`](./run_test_matrices.py) | Matrix 1 (noise sweep 0%--10%) and Matrix 2 (hyperparameter sweep) |
| [`visualize_matrices.py`](./visualize_matrices.py) | Plotting utilities for Matrix 1 and Matrix 2 results |
| [`optimize_pinn.py`](./optimize_pinn.py) | 300-epoch five-architecture tournament (Standard MLP, Modified Highway, Fourier) |
| [`train_1500_comparison.py`](./train_1500_comparison.py) | Multi-seed long-run comparison (1,500 and 4,000 epochs) with 50 held-out validation particles |
| `experiment_results/` | CSV logs and summary plots for Matrices 1--2 and the 300-epoch benchmark |
| `results_1500/` | Multi-seed JSON training histories (seeds 0, 1, 2) and final reconstruction figures |
| `figures/` | Flow-field and training diagnostic figures |

## Setup and Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the pipeline:

```bash
# 1. Generate DNS ground truth and synthetic PTV dataset
python generate_ptv_dataset.py

# 2. Run Matrix 1 (noise sensitivity) and Matrix 2 (hyperparameter sweep)
python run_test_matrices.py

# 3. Run the 300-epoch five-architecture tournament
python optimize_pinn.py

# 4. Run the multi-seed long-run comparison (example: Modified Highway, seed 0, 1500 epochs)
python train_1500_comparison.py highway 0 1500
python train_1500_comparison.py mlp 0 1500
python train_1500_comparison.py mlp 0 4000
```

## Summary of Key Results ($2\%$ PTV Noise)

| Configuration | Epochs | Params | Speed Rel. $L_2$ | Vector Rel. $L_2$ |
|---|---:|---:|---:|---:|
| Baseline Standard MLP ($4 \times 48$, Tanh, $w_{\text{pde}}=1.0$) | 150 | 7,395 | 87.08% | -- |
| Standard MLP ($4 \times 48$, GELU, $w_{\text{pde}}=0.2$) | 300 | 7,395 | 18.95% | -- |
| Modified Highway PINN ($4 \times 64$, GELU, $w_{\text{pde}}=0.2$) | 300 | 17,347 | 16.22% | -- |
| Standard MLP ($4 \times 48$, GELU, 3-seed mean $\pm$ std) | 1,500 | 7,395 | $8.62 \pm 1.06\%$ | $10.81 \pm 1.05\%$ |
| Standard MLP ($4 \times 48$, GELU, 3-seed mean $\pm$ std) | 4,000 | 7,395 | $3.35 \pm 0.31\%$ | $4.28 \pm 0.37\%$ |
| **Modified Highway PINN ($4 \times 64$, GELU, 3-seed mean $\pm$ std)** | **1,500** | **17,347** | **$2.89 \pm 0.17\%$** | **$3.49 \pm 0.30\%$** |

On the 50 held-out validation particles (1,850 readings), the 1,500-epoch Modified Highway PINN achieves a validation data loss of `0.00082` versus `0.00080` on training particles, matching the theoretical $2\%$ Gaussian noise floor ($2 \times 0.02^2 = 0.00080$).
