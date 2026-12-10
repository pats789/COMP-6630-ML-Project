"""
Time-Dependent Particle Tracking Velocimetry (PTV) Simulator
Advects tracer particles through the simulated lid-driven cavity flow field
and generates synthetic PTV data for PINN training with realistic noise options.
"""

import numpy as np
import csv
from scipy.interpolate import RegularGridInterpolator
from typing import Dict, Tuple, Optional


class PTVParticleTracker:
    """
    Simulates tracer particle motion in a time-dependent 2D velocity field:
        dX_p/dt = u(X_p, Y_p, t)
        dY_p/dt = v(X_p, Y_p, t)
    using 4th-Order Runge-Kutta (RK4) with spatiotemporal interpolation.
    """

    def __init__(
        self,
        flow_data: Dict[str, np.ndarray],
        bounds: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    ):
        """
        Parameters:
            flow_data: Dictionary from LidDrivenCavitySolver.simulate containing:
                       'times', 'x', 'y', 'u', 'v', 'p'
            bounds: (xmin, xmax, ymin, ymax) of the cavity domain
        """
        self.times = flow_data["times"]
        self.x = flow_data["x"]
        self.y = flow_data["y"]
        self.u_field = flow_data["u"]  # shape (Nt, Ny, Nx)
        self.v_field = flow_data["v"]  # shape (Nt, Ny, Nx)

        self.xmin, self.xmax, self.ymin, self.ymax = bounds
        self.wall_buffer = 0.01  # keep particles inside boundaries

        # Build spatiotemporal interpolators (t, y, x) -> velocity
        # RegularGridInterpolator handles 3D grid: time, y-coord, x-coord
        self._interp_u = RegularGridInterpolator(
            (self.times, self.y, self.x),
            self.u_field,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        self._interp_v = RegularGridInterpolator(
            (self.times, self.y, self.x),
            self.v_field,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

    def velocity_at(self, positions: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Evaluates (u, v) at particle positions [[x1, y1], [x2, y2], ...] at time t.
        Clamps t within [times[0], times[-1]] and positions within cavity bounds.
        """
        t_clamped = np.clip(t, self.times[0], self.times[-1])
        n_p = positions.shape[0]

        # Clamp positions slightly inside wall boundaries
        x_c = np.clip(positions[:, 0], self.xmin + self.wall_buffer, self.xmax - self.wall_buffer)
        y_c = np.clip(positions[:, 1], self.ymin + self.wall_buffer, self.ymax - self.wall_buffer)

        # Points shape for interpolator: (N, 3) in order (t, y, x)
        query_pts = np.empty((n_p, 3), dtype=np.float64)
        query_pts[:, 0] = t_clamped
        query_pts[:, 1] = y_c
        query_pts[:, 2] = x_c

        u_val = self._interp_u(query_pts)
        v_val = self._interp_v(query_pts)

        return u_val, v_val

    def seed_particles(
        self,
        n_particles: int = 200,
        distribution: str = "uniform",
        seed: Optional[int] = 42,
    ) -> np.ndarray:
        """
        Seeds initial positions of tracer particles.
        distribution: 'uniform' (random Latin Hypercube-like), 'grid', or 'annulus' (around vortex center).
        """
        if seed is not None:
            np.random.seed(seed)

        bx0 = self.xmin + 2.0 * self.wall_buffer
        bx1 = self.xmax - 2.0 * self.wall_buffer
        by0 = self.ymin + 2.0 * self.wall_buffer
        by1 = self.ymax - 2.0 * self.wall_buffer

        if distribution == "uniform":
            px = np.random.uniform(bx0, bx1, n_particles)
            py = np.random.uniform(by0, by1, n_particles)
            return np.column_stack([px, py])

        elif distribution == "grid":
            n_side = int(np.ceil(np.sqrt(n_particles)))
            gx = np.linspace(bx0, bx1, n_side)
            gy = np.linspace(by0, by1, n_side)
            GX, GY = np.meshgrid(gx, gy)
            pts = np.column_stack([GX.flatten(), GY.flatten()])
            return pts[:n_particles]

        elif distribution == "vortex_core":
            # Seed dense cluster near center (0.5, 0.6) and some diffuse particles
            n_core = int(0.7 * n_particles)
            n_diffuse = n_particles - n_core
            r = np.random.uniform(0.05, 0.35, n_core)
            theta = np.random.uniform(0, 2 * np.pi, n_core)
            cx, cy = 0.5, 0.6
            core_x = np.clip(cx + r * np.cos(theta), bx0, bx1)
            core_y = np.clip(cy + r * np.sin(theta), by0, by1)

            diff_x = np.random.uniform(bx0, bx1, n_diffuse)
            diff_y = np.random.uniform(by0, by1, n_diffuse)

            px = np.concatenate([core_x, diff_x])
            py = np.concatenate([core_y, diff_y])
            return np.column_stack([px, py])

        else:
            raise ValueError(f"Unknown distribution: {distribution}")

    def track(
        self,
        initial_positions: np.ndarray,
        dt_track: float = 0.005,
        t_start: float = 0.0,
        t_end: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Integrates particle trajectories using RK4 scheme.
        Returns dictionary with:
            'trajectory_times': array of time points
            'trajectories': array of shape (Nt_track, Np, 2)
            'true_velocities': array of shape (Nt_track, Np, 2)
        """
        if t_end is None:
            t_end = self.times[-1]

        t_track = np.arange(t_start, t_end + 1e-9, dt_track)
        n_times = len(t_track)
        n_p = len(initial_positions)

        trajectories = np.zeros((n_times, n_p, 2), dtype=np.float64)
        velocities = np.zeros((n_times, n_p, 2), dtype=np.float64)

        current_pos = initial_positions.copy()
        trajectories[0] = current_pos

        u0, v0 = self.velocity_at(current_pos, t_track[0])
        velocities[0, :, 0] = u0
        velocities[0, :, 1] = v0

        for step in range(n_times - 1):
            t_curr = t_track[step]
            dt = t_track[step + 1] - t_curr

            # RK4 Stage 1
            k1_u, k1_v = self.velocity_at(current_pos, t_curr)
            k1 = np.column_stack([k1_u, k1_v])

            # RK4 Stage 2
            pos_k2 = current_pos + 0.5 * dt * k1
            k2_u, k2_v = self.velocity_at(pos_k2, t_curr + 0.5 * dt)
            k2 = np.column_stack([k2_u, k2_v])

            # RK4 Stage 3
            pos_k3 = current_pos + 0.5 * dt * k2
            k3_u, k3_v = self.velocity_at(pos_k3, t_curr + 0.5 * dt)
            k3 = np.column_stack([k3_u, k3_v])

            # RK4 Stage 4
            pos_k4 = current_pos + dt * k3
            k4_u, k4_v = self.velocity_at(pos_k4, t_curr + dt)
            k4 = np.column_stack([k4_u, k4_v])

            # Update position
            new_pos = current_pos + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

            # Reflective / clamp soft boundary condition near cavity walls
            b_min_x = self.xmin + self.wall_buffer
            b_max_x = self.xmax - self.wall_buffer
            b_min_y = self.ymin + self.wall_buffer
            b_max_y = self.ymax - self.wall_buffer

            new_pos[:, 0] = np.clip(new_pos[:, 0], b_min_x, b_max_x)
            new_pos[:, 1] = np.clip(new_pos[:, 1], b_min_y, b_max_y)

            current_pos = new_pos
            trajectories[step + 1] = current_pos

            u_new, v_new = self.velocity_at(current_pos, t_track[step + 1])
            velocities[step + 1, :, 0] = u_new
            velocities[step + 1, :, 1] = v_new

        return {
            "times": t_track,
            "trajectories": trajectories,     # (Nt, Np, 2)
            "velocities": velocities,         # (Nt, Np, 2)
        }

    def generate_ptv_dataset(
        self,
        n_particles: int = 150,
        distribution: str = "uniform",
        camera_fps: float = 50.0,
        t_start: float = 0.1,
        t_end: Optional[float] = None,
        noise_level: float = 0.02,
        seed: int = 42,
    ) -> Dict[str, np.ndarray]:
        """
        Generates simulated PTV dataset structured specifically for PINN data loss.

        Parameters:
            n_particles: Number of tracked tracer particles
            distribution: Seeding distribution ('uniform', 'grid', 'vortex_core')
            camera_fps: Simulated camera capture frequency (frames per second)
            t_start: Start observation time (allows initial flow development)
            t_end: End observation time
            noise_level: Relative Gaussian noise std dev added to measured velocity
                         (e.g., 0.02 = 2% of characteristic velocity U_ref)
            seed: Random seed for reproducibility

        Returns:
            Dictionary with tabular PINN data arrays:
                't', 'x', 'y': Spatiotemporal coordinates of PTV points
                'u_obs', 'v_obs': Measured (noisy) velocity components
                'u_true', 'v_true': Exact ground truth velocities
                'particle_id': Integer tracking ID of each particle
                'df': Pandas DataFrame with all columns
        """
        init_pos = self.seed_particles(n_particles=n_particles, distribution=distribution, seed=seed)
        dt_cam = 1.0 / camera_fps

        track_results = self.track(
            initial_positions=init_pos,
            dt_track=dt_cam,
            t_start=t_start,
            t_end=t_end,
        )

        times = track_results["times"]
        traj = track_results["trajectories"]  # (Nt, Np, 2)
        vel = track_results["velocities"]     # (Nt, Np, 2)

        nt, np_count, _ = traj.shape
        total_obs = nt * np_count

        # Flatten arrays for PINN dataset
        t_flat = np.repeat(times, np_count)
        particle_ids = np.tile(np.arange(np_count), nt)
        x_flat = traj[:, :, 0].flatten()
        y_flat = traj[:, :, 1].flatten()
        u_true = vel[:, :, 0].flatten()
        v_true = vel[:, :, 1].flatten()

        # Add synthetic experimental measurement noise
        np.random.seed(seed + 100)
        u_ref = 1.0  # characteristic lid velocity
        sigma = noise_level * u_ref

        u_noise = np.random.normal(0.0, sigma, size=total_obs) if sigma > 0 else 0.0
        v_noise = np.random.normal(0.0, sigma, size=total_obs) if sigma > 0 else 0.0

        u_obs = u_true + u_noise
        v_obs = v_true + v_noise

        result = {
            "t": t_flat,
            "x": x_flat,
            "y": y_flat,
            "u_obs": u_obs,
            "v_obs": v_obs,
            "u_true": u_true,
            "v_true": v_true,
            "particle_id": particle_ids,
            "track_times": times,
            "trajectories": traj,
            "noise_level": noise_level,
        }

        try:
            import pandas as pd
            result["df"] = pd.DataFrame({
                "particle_id": particle_ids,
                "t": t_flat,
                "x": x_flat,
                "y": y_flat,
                "u_obs": u_obs,
                "v_obs": v_obs,
                "u_true": u_true,
                "v_true": v_true,
            })
        except ImportError:
            result["df"] = None

        return result

    def export_csv(self, ptv_data: Dict[str, np.ndarray], filepath: str):
        """Exports PTV points to CSV file."""
        headers = ["particle_id", "t", "x", "y", "u_obs", "v_obs", "u_true", "v_true"]
        data_matrix = np.column_stack([
            ptv_data["particle_id"],
            ptv_data["t"],
            ptv_data["x"],
            ptv_data["y"],
            ptv_data["u_obs"],
            ptv_data["v_obs"],
            ptv_data["u_true"],
            ptv_data["v_true"],
        ])
        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(data_matrix)

    def export_npz(self, ptv_data: Dict[str, np.ndarray], filepath: str):
        """Exports PTV dataset to compressed .npz archive ready for PyTorch/TensorFlow."""
        np.savez_compressed(
            filepath,
            t=ptv_data["t"],
            x=ptv_data["x"],
            y=ptv_data["y"],
            u_obs=ptv_data["u_obs"],
            v_obs=ptv_data["v_obs"],
            u_true=ptv_data["u_true"],
            v_true=ptv_data["v_true"],
            particle_id=ptv_data["particle_id"],
            trajectories=ptv_data["trajectories"],
            track_times=ptv_data["track_times"],
            noise_level=ptv_data["noise_level"],
        )
