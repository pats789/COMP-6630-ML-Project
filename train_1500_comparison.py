"""
Long-run comparison: Modified Highway PINN (4x64, GELU) vs Standard MLP (4x48, GELU).

Same data, loss weights, learning rate and schedule shape as optimize_pinn.py,
but trained for 1500 epochs instead of 300, with the error logged during training.

Usage:  python train_1500_comparison.py <highway|mlp> <seed> [epochs]
Output: results_1500/<model>_seed<seed>.json / .pth / _fields.npz
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from generate_ptv_dataset import sample_pinn_collocation_points
from optimize_pinn import ModifiedHighwayPINN, StandardMLPPINN, compute_ns_residual
from particle_tracker import PTVParticleTracker

OUT_DIR = "results_1500"
LOG_EVERY = 25
W_DATA, W_PDE, W_BC = 2.0, 0.2, 1.5


def lid_velocity(t, x):
    return (1.0 - np.exp(-3.0 * t)) * (1.0 + 0.25 * np.sin(2.0 * np.pi * t)) * 16.0 * x**2 * (1.0 - x) ** 2


def col(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32).reshape(-1, 1)


def predict_grid(model, X, Y, t_val):
    n = X.size
    with torch.no_grad():
        u, v = model.predict_velocity(col(X.flatten()), col(Y.flatten()), col(np.full(n, t_val)))
    return u.numpy().reshape(X.shape), v.numpy().reshape(X.shape)


def grid_errors(model, flow, X, Y):
    """Returns (speed-only error at t=0.3/0.5/0.8 as in optimize_pinn.py,
                full vector error over every saved frame with t >= 0.1)."""
    times = flow["times"]
    mag = []
    for t_val in (0.3, 0.5, 0.8):
        i = int(np.argmin(np.abs(times - t_val)))
        up, vp = predict_grid(model, X, Y, times[i])
        s_gt = np.hypot(flow["u"][i], flow["v"][i])
        mag.append(np.linalg.norm(np.hypot(up, vp) - s_gt) / np.linalg.norm(s_gt))

    num = den = 0.0
    for i in np.where(times >= 0.1 - 1e-9)[0]:
        up, vp = predict_grid(model, X, Y, times[i])
        num += np.sum((up - flow["u"][i]) ** 2 + (vp - flow["v"][i]) ** 2)
        den += np.sum(flow["u"][i] ** 2 + flow["v"][i] ** 2)
    return float(np.mean(mag) * 100.0), float(np.sqrt(num / den) * 100.0)


def main():
    kind = sys.argv[1]
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    torch.set_num_threads(2)
    os.makedirs(OUT_DIR, exist_ok=True)
    tag = f"{kind}_seed{seed}" if epochs == 1500 else f"{kind}_ep{epochs}_seed{seed}"

    raw = np.load("cavity_ground_truth_flow.npz")
    flow = {k: raw[k] for k in ("times", "x", "y", "u", "v", "p")}
    flow["reynolds"] = float(raw["reynolds"])
    X, Y = np.meshgrid(flow["x"], flow["y"])

    # Training data: identical to the optimize_pinn.py tournament.
    tracker = PTVParticleTracker(flow)
    ptv = tracker.generate_ptv_dataset(n_particles=200, distribution="vortex_core",
                                       camera_fps=40.0, noise_level=0.02, seed=42)
    # Validation data: 50 different particles the network never trains on.
    val = tracker.generate_ptv_dataset(n_particles=50, distribution="vortex_core",
                                       camera_fps=40.0, noise_level=0.02, seed=7)
    colloc = sample_pinn_collocation_points(n_collocation=5000, n_boundary=1000, seed=42)

    x_p, y_p, t_p = col(ptv["x"]), col(ptv["y"]), col(ptv["t"])
    u_p, v_p = col(ptv["u_obs"]), col(ptv["v_obs"])
    x_v, y_v, t_v = col(val["x"]), col(val["y"]), col(val["t"])
    u_v, v_v = col(val["u_obs"]), col(val["v_obs"])

    c = colloc["collocation"]
    t_c, x_c, y_c = (col(c[:, i]).requires_grad_(True) for i in range(3))
    walls = np.vstack([colloc["bc_walls"][k] for k in ("bottom", "left", "right")])
    t_w, x_w, y_w = (col(walls[:, i]) for i in range(3))
    top = colloc["bc_walls"]["top"]
    t_t, x_t, y_t = (col(top[:, i]) for i in range(3))
    u_t = col(lid_velocity(top[:, 0], top[:, 1]))

    torch.manual_seed(seed)
    np.random.seed(seed)
    if kind == "highway":
        model = ModifiedHighwayPINN(in_dim=3, hidden_dim=64, num_layers=4, activation="gelu", reynolds=100.0)
    elif kind == "mlp":
        model = StandardMLPPINN(hidden_dim=48, num_layers=4, activation="gelu", reynolds=100.0)
    else:
        raise SystemExit(f"unknown model '{kind}'")
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    mse = nn.MSELoss()
    hist = {k: [] for k in ("epoch", "loss_total", "loss_data", "loss_pde", "loss_bc",
                            "val_data", "err_speed_pct", "err_vector_pct", "elapsed_s")}

    print(f"[{tag}] params={n_params:,} train_pts={len(x_p)} val_pts={len(x_v)} epochs={epochs}", flush=True)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        up, vp, _ = model(x_p, y_p, t_p)
        l_data = mse(up, u_p) + mse(vp, v_p)
        ru, rv, rc = compute_ns_residual(model, x_c, y_c, t_c)
        l_pde = (ru**2).mean() + (rv**2).mean() + 0.5 * (rc**2).mean()
        uw, vw, _ = model(x_w, y_w, t_w)
        ut, vt, _ = model(x_t, y_t, t_t)
        l_bc = (uw**2).mean() + (vw**2).mean() + mse(ut, u_t) + (vt**2).mean()
        loss = W_DATA * l_data + W_PDE * l_pde + W_BC * l_bc
        loss.backward()
        opt.step()
        sched.step()

        if ep == 1 or ep % LOG_EVERY == 0:
            model.eval()
            with torch.no_grad():
                uv, vv, _ = model(x_v, y_v, t_v)
                l_val = (mse(uv, u_v) + mse(vv, v_v)).item()
            e_speed, e_vec = grid_errors(model, flow, X, Y)
            for k, val_ in zip(hist, (ep, loss.item(), l_data.item(), l_pde.item(), l_bc.item(),
                                      l_val, e_speed, e_vec, time.time() - t0)):
                hist[k].append(val_)
            if ep % 100 == 0 or ep == 1:
                print(f"[{tag}] ep {ep:5d} total={loss.item():.5f} data={l_data.item():.5f} "
                      f"val={l_val:.5f} pde={l_pde.item():.5f} bc={l_bc.item():.5f} "
                      f"err_speed={e_speed:.2f}% err_vec={e_vec:.2f}% t={time.time()-t0:.0f}s", flush=True)

    train_time = hist["elapsed_s"][-1]
    torch.save(model.state_dict(), os.path.join(OUT_DIR, f"{tag}.pth"))

    fields = {"x": flow["x"], "y": flow["y"]}
    for t_val in (0.3, 0.5, 0.8):
        i = int(np.argmin(np.abs(flow["times"] - t_val)))
        up, vp = predict_grid(model, X, Y, flow["times"][i])
        key = f"{t_val:.1f}"
        fields[f"u_pred_{key}"], fields[f"v_pred_{key}"] = up, vp
        fields[f"u_gt_{key}"], fields[f"v_gt_{key}"] = flow["u"][i], flow["v"][i]
    np.savez_compressed(os.path.join(OUT_DIR, f"{tag}_fields.npz"), **fields)

    with open(os.path.join(OUT_DIR, f"{tag}.json"), "w") as f:
        json.dump({"model": kind, "seed": seed, "epochs": epochs, "n_params": n_params,
                   "n_train": len(x_p), "n_val": len(x_v), "train_time_s": train_time,
                   "history": hist}, f)
    print(f"[{tag}] DONE in {train_time:.0f}s  err_speed={hist['err_speed_pct'][-1]:.2f}%  "
          f"err_vec={hist['err_vector_pct'][-1]:.2f}%", flush=True)


if __name__ == "__main__":
    main()
