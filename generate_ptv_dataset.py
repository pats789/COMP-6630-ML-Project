"""
Master Script: Generate Simulated Time-Dependent PTV Dataset for PINN Training
Solves 2D unsteady Lid-Driven Cavity flow, tracks tracer particles (PTV),
adds realistic experimental noise, and exports ready-to-train datasets for PINNs.
"""

import os
import time
import numpy as np
from flow_solver import LidDrivenCavitySolver
from particle_tracker import PTVParticleTracker
from visualize_ptv import (
    plot_flow_field_and_trajectories,
    plot_ptv_vector_comparison,
    plot_spatiotemporal_distribution,
)


def sample_pinn_collocation_points(
    n_collocation: int = 5000,
    n_boundary: int = 1000,
    t_span: tuple = (0.0, 1.0),
    bounds: tuple = (0.0, 1.0, 0.0, 1.0),
    seed: int = 42,
) -> dict:
    """
    Samples interior collocation points (t, x, y) for PINN physics loss (Navier-Stokes residual)
    and boundary/initial points for boundary condition losses.
    """
    np.random.seed(seed)
    t0, t1 = t_span
    xmin, xmax, ymin, ymax = bounds

    # 1. Interior collocation points (space-time Latin Hypercube / Uniform)
    t_c = np.random.uniform(t0, t1, n_collocation)
    x_c = np.random.uniform(xmin, xmax, n_collocation)
    y_c = np.random.uniform(ymin, ymax, n_collocation)

    # 2. Initial condition points at t = 0 (fluid initially at rest u=0, v=0)
    n_ic = n_boundary // 2
    t_ic = np.zeros(n_ic)
    x_ic = np.random.uniform(xmin, xmax, n_ic)
    y_ic = np.random.uniform(ymin, ymax, n_ic)
    u_ic = np.zeros(n_ic)
    v_ic = np.zeros(n_ic)

    # 3. Boundary points (no-slip walls and moving lid)
    n_wall = n_boundary // 4
    # Bottom wall (y = 0)
    t_bot = np.random.uniform(t0, t1, n_wall)
    x_bot = np.random.uniform(xmin, xmax, n_wall)
    y_bot = np.zeros(n_wall)

    # Left wall (x = 0)
    t_left = np.random.uniform(t0, t1, n_wall)
    x_left = np.zeros(n_wall)
    y_left = np.random.uniform(ymin, ymax, n_wall)

    # Right wall (x = 1)
    t_right = np.random.uniform(t0, t1, n_wall)
    x_right = np.ones(n_wall) * xmax
    y_right = np.random.uniform(ymin, ymax, n_wall)

    # Top moving lid (y = 1)
    t_top = np.random.uniform(t0, t1, n_wall)
    x_top = np.random.uniform(xmin, xmax, n_wall)
    y_top = np.ones(n_wall) * ymax

    return {
        "collocation": np.column_stack([t_c, x_c, y_c]),  # (N_c, 3): (t, x, y)
        "ic": {
            "coords": np.column_stack([t_ic, x_ic, y_ic]),
            "u": u_ic,
            "v": v_ic,
        },
        "bc_walls": {
            "bottom": np.column_stack([t_bot, x_bot, y_bot]),
            "left": np.column_stack([t_left, x_left, y_left]),
            "right": np.column_stack([t_right, x_right, y_right]),
            "top": np.column_stack([t_top, x_top, y_top]),
        },
    }


def main():
    print("=" * 70)
    print("  SIMULATED 2D TIME-DEPENDENT CAVITY FLOW & PTV DATASET GENERATOR")
    print("=" * 70)

    # 1. Physics & Numerical Parameters
    REYNOLDS = 100.0         # Reynolds number Re = U_0 * L / nu
    NX, NY = 65, 65          # Cavity spatial grid resolution
    T_TOTAL = 1.0            # Total flow simulation duration (seconds)
    DT = 0.002               # Flow solver time step (s)
    SAVE_INTERVAL = 0.01     # Snapshot recording interval (s)

    # Time-dependent lid velocity:
    # U_lid(x, t) = (1 - exp(-3t)) * (1 + 0.3 * sin(2*pi*t)) * 16 * x^2 * (1-x)^2
    print(f"\n[Step 1/4] Running 2D Unsteady Navier-Stokes Solver:")
    print(f"  Reynolds Number (Re): {REYNOLDS}")
    print(f"  Grid Resolution:      {NX} x {NY}")
    print(f"  Time Step (dt):       {DT} s")
    print(f"  Total Duration:       {T_TOTAL} s ({int(T_TOTAL/DT)} steps)")

    solver = LidDrivenCavitySolver(
        nx=NX,
        ny=NY,
        reynolds=REYNOLDS,
        dt=DT,
        regularize_lid=True,
    )

    t0 = time.time()
    flow_data = solver.simulate(
        t_total=T_TOTAL,
        save_interval=SAVE_INTERVAL,
        callback=lambda t, total: print(f"  Progress: t = {t:.2f}s / {total:.2f}s ({(t/total)*100:.0f}%)"),
    )
    t_solve = time.time() - t0
    print(f"  CFD Simulation complete in {t_solve:.2f}s! ({len(flow_data['times'])} snapshots stored)")

    # 2. Particle Tracking Velocimetry (PTV) Parameters
    N_PARTICLES = 1000        # Number of tracer particles
    CAMERA_FPS = 40.0        # Simulated camera frame rate (40 Hz -> dt = 0.025 s)
    T_START = 0.05           # Start recording after initial flow kick
    T_END = T_TOTAL          # End recording
    NOISE_LEVEL = 0.02       # 2% Gaussian measurement noise on velocities
    SEED = 42

    print(f"\n[Step 2/4] Simulating Particle Tracking Velocimetry (PTV):")
    print(f"  Number of particles:  {N_PARTICLES}")
    print(f"  Camera Frame Rate:    {CAMERA_FPS} fps (dt = {1.0/CAMERA_FPS:.3f} s)")
    print(f"  Observation Window:   [{T_START:.2f} s, {T_END:.2f} s]")
    print(f"  Measurement Noise:    {NOISE_LEVEL * 100:.1f}%")

    tracker = PTVParticleTracker(flow_data)
    ptv_data = tracker.generate_ptv_dataset(
        n_particles=N_PARTICLES,
        distribution="vortex_core",  # combination of core cluster + cavity spread
        camera_fps=CAMERA_FPS,
        t_start=T_START,
        t_end=T_END,
        noise_level=NOISE_LEVEL,
        seed=SEED,
    )

    total_ptv_points = len(ptv_data["t"])
    print(f"  Generated {total_ptv_points} PTV observation points across {len(ptv_data['track_times'])} frames.")

    # 3. Collocation Points for PINN Physics Loss
    print(f"\n[Step 3/4] Generating Space-Time Collocation & Boundary Points for PINN:")
    pinn_colloc = sample_pinn_collocation_points(
        n_collocation=6000,
        n_boundary=1200,
        t_span=(T_START, T_END),
        bounds=(0.0, 1.0, 0.0, 1.0),
        seed=SEED,
    )
    print(f"  Collocation points (t, x, y): {len(pinn_colloc['collocation'])}")
    print(f"  Initial condition points:    {len(pinn_colloc['ic']['coords'])}")

    # 4. Export Datasets & Visualizations
    print(f"\n[Step 4/4] Exporting Files and Visualizations:")

    # Export CSV for PTV
    csv_file = "ptv_dataset.csv"
    tracker.export_csv(ptv_data, csv_file)
    print(f"  -> Exported tabular PTV points to {csv_file}")

    # Export compressed NPZ bundle containing PTV, Collocation, and Solver metadata
    npz_file = "ptv_pinn_dataset.npz"
    np.savez_compressed(
        npz_file,
        # PTV Data Points (for PINN Data Loss)
        t_ptv=ptv_data["t"],
        x_ptv=ptv_data["x"],
        y_ptv=ptv_data["y"],
        u_ptv=ptv_data["u_obs"],
        v_ptv=ptv_data["v_obs"],
        u_true_ptv=ptv_data["u_true"],
        v_true_ptv=ptv_data["v_true"],
        particle_id=ptv_data["particle_id"],
        # Trajectories
        trajectories=ptv_data["trajectories"],
        track_times=ptv_data["track_times"],
        # PINN Collocation & Boundary Points
        collocation_points=pinn_colloc["collocation"],
        ic_coords=pinn_colloc["ic"]["coords"],
        bc_bottom=pinn_colloc["bc_walls"]["bottom"],
        bc_left=pinn_colloc["bc_walls"]["left"],
        bc_right=pinn_colloc["bc_walls"]["right"],
        bc_top=pinn_colloc["bc_walls"]["top"],
        # Physics Parameters
        reynolds=REYNOLDS,
        noise_level=NOISE_LEVEL,
    )
    print(f"  -> Exported complete PINN bundle to {npz_file}")

    # Export Full CFD Ground Truth Grid for Evaluation
    cfd_ground_truth_file = "cavity_ground_truth_flow.npz"
    np.savez_compressed(
        cfd_ground_truth_file,
        times=flow_data["times"],
        x=flow_data["x"],
        y=flow_data["y"],
        u=flow_data["u"],
        v=flow_data["v"],
        p=flow_data["p"],
        reynolds=REYNOLDS,
    )
    print(f"  -> Exported CFD ground truth flow field to {cfd_ground_truth_file}")

    # Generate visual diagnostics
    plot_flow_field_and_trajectories(
        flow_data, ptv_data, output_path="cavity_ptv_trajectories.png", snapshot_idx=-1
    )
    plot_ptv_vector_comparison(
        ptv_data, time_idx=len(ptv_data["track_times"]) // 2, output_path="ptv_vector_field.png"
    )
    plot_spatiotemporal_distribution(
        ptv_data, output_path="ptv_spatiotemporal_distribution.png"
    )

    print("\n" + "=" * 70)
    print("  SIMULATION & DATA GENERATION FINISHED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()

