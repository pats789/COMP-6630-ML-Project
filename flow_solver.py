"""
2D Unsteady Navier-Stokes Solver for Lid-Driven Cavity Flow
Implements Chorin's Projection Method (Fractional Step) on a collocated/regular grid
with regularized or uniform lid boundary conditions and time-dependent driving velocity.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Callable, Optional, Tuple, Dict


class LidDrivenCavitySolver:
    """
    Solves the 2D incompressible Navier-Stokes equations:
        du/dt + u*du/dx + v*du/dy = -1/rho * dp/dx + nu * (d2u/dx2 + d2u/dy2)
        dv/dt + u*dv/dx + v*dv/dy = -1/rho * dp/dy + nu * (d2v/dx2 + d2v/dy2)
        du/dx + dv/dy = 0
    on domain [0, L] x [0, H] with no-slip walls and top lid velocity u_lid(x, t).
    """

    def __init__(
        self,
        nx: int = 65,
        ny: int = 65,
        lx: float = 1.0,
        ly: float = 1.0,
        reynolds: float = 100.0,
        dt: float = 0.002,
        lid_velocity_fn: Optional[Callable[[np.ndarray, float], np.ndarray]] = None,
        regularize_lid: bool = True,
    ):
        """
        Parameters:
            nx, ny: Grid resolution in x and y
            lx, ly: Cavity dimensions (default 1.0 x 1.0)
            reynolds: Reynolds number Re = U_0 * L / nu
            dt: Time step size (must satisfy CFL condition)
            lid_velocity_fn: Function u_lid(x, t) -> array of velocities along top wall
            regularize_lid: If True, smoothes velocity near corners to avoid singularities
        """
        self.nx = nx
        self.ny = ny
        self.lx = lx
        self.ly = ly
        self.reynolds = reynolds
        self.nu = 1.0 / reynolds
        self.dt = dt
        self.regularize_lid = regularize_lid

        self.dx = lx / (nx - 1)
        self.dy = ly / (ny - 1)

        self.x = np.linspace(0, lx, nx)
        self.y = np.linspace(0, ly, ny)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        # Default time-dependent lid: smooth startup + oscillation: U(t) = 1.0 * (1 - exp(-3t)) * (1 + 0.2*sin(2*pi*t))
        if lid_velocity_fn is None:
            self.lid_velocity_fn = self._default_lid_velocity
        else:
            self.lid_velocity_fn = lid_velocity_fn

        # Fields: u, v, p (shape: (ny, nx))
        self.u = np.zeros((ny, nx), dtype=np.float64)
        self.v = np.zeros((ny, nx), dtype=np.float64)
        self.p = np.zeros((ny, nx), dtype=np.float64)

        # Pre-factorize Poisson equation matrix for pressure
        self._init_pressure_poisson_solver()

    def _default_lid_velocity(self, x: np.ndarray, t: float) -> np.ndarray:
        """
        Smooth startup followed by periodic oscillation.
        U_lid(x, t) = (1 - exp(-4*t)) * (1.0 + 0.3 * sin(2*pi*t))
        """
        # Time modulation
        time_factor = (1.0 - np.exp(-3.0 * t)) * (1.0 + 0.25 * np.sin(2.0 * np.pi * t))
        # Spatial profile (regularized to eliminate corner singularity)
        if self.regularize_lid:
            # 16 * x^2 * (1 - x)^2 normalized so max is 1 at x = 0.5
            spatial_factor = 16.0 * (x ** 2) * ((1.0 - x) ** 2)
        else:
            spatial_factor = np.ones_like(x)
            spatial_factor[0] = 0.0
            spatial_factor[-1] = 0.0

        return time_factor * spatial_factor

    def _init_pressure_poisson_solver(self):
        """
        Constructs discrete 2D Laplacian operator with Neumann boundary conditions
        and precomputes sparse LU factorization for fast O(N) pressure Poisson solves.
        """
        nx, ny = self.nx, self.ny
        dx, dy = self.dx, self.dy
        N = nx * ny

        # 1D Laplacian in x with Neumann BC: d p / dx = 0
        def build_1d_neumann(n, d):
            diag = -2.0 * np.ones(n)
            off_diag = np.ones(n - 1)
            M = sp.diags([off_diag, diag, off_diag], [-1, 0, 1], shape=(n, n), format='lil')
            # Boundary ghost points: p[-1] = p[1], so M[0, 1] = 2.0; M[-1, -2] = 2.0
            M[0, 0] = -2.0
            M[0, 1] = 2.0
            M[-1, -1] = -2.0
            M[-1, -2] = 2.0
            return M.tocsc() / (d * d)

        Lx = build_1d_neumann(nx, dx)
        Ly = build_1d_neumann(ny, dy)

        # 2D Laplacian = Ly (x) I_x + I_y (x) Lx
        L2d = sp.kronsum(Ly, Lx).tolil()

        # Pin pressure at bottom-left corner (0, 0) to fix gauge pressure p(0, 0) = 0
        L2d[0, :] = 0.0
        L2d[0, 0] = 1.0

        self.laplacian_2d = L2d.tocsc()
        self.poisson_lu = spla.splu(self.laplacian_2d)

    def step(self, t: float):
        """
        Advances the Navier-Stokes solution by one time step dt from time t.
        """
        dt = self.dt
        dx = self.dx
        dy = self.dy
        nu = self.nu
        u = self.u
        v = self.v

        # 1. Advection terms (upwind or central difference)
        # Using central differences for smooth flows:
        du_dx = (u[:, 2:] - u[:, :-2]) / (2.0 * dx)
        du_dy = (u[2:, :] - u[:-2, :]) / (2.0 * dy)
        dv_dx = (v[:, 2:] - v[:, :-2]) / (2.0 * dx)
        dv_dy = (v[2:, :] - v[:-2, :]) / (2.0 * dy)

        u_mid = u[1:-1, 1:-1]
        v_mid = v[1:-1, 1:-1]

        adv_u = u_mid * du_dx[1:-1, :] + v_mid * du_dy[:, 1:-1]
        adv_v = u_mid * dv_dx[1:-1, :] + v_mid * dv_dy[:, 1:-1]

        # 2. Diffusion terms (central difference)
        d2u_dx2 = (u[1:-1, 2:] - 2.0 * u_mid + u[1:-1, :-2]) / (dx * dx)
        d2u_dy2 = (u[2:, 1:-1] - 2.0 * u_mid + u[:-2, 1:-1]) / (dy * dy)
        diff_u = nu * (d2u_dx2 + d2u_dy2)

        d2v_dx2 = (v[1:-1, 2:] - 2.0 * v_mid + v[1:-1, :-2]) / (dx * dx)
        d2v_dy2 = (v[2:, 1:-1] - 2.0 * v_mid + v[:-2, 1:-1]) / (dy * dy)
        diff_v = nu * (d2v_dx2 + d2v_dy2)

        # 3. Intermediate velocity u*, v* (Predictor step)
        u_star = np.copy(u)
        v_star = np.copy(v)

        u_star[1:-1, 1:-1] = u_mid + dt * (-adv_u + diff_u)
        v_star[1:-1, 1:-1] = v_mid + dt * (-adv_v + diff_v)

        # Apply intermediate boundary conditions
        u_lid = self.lid_velocity_fn(self.x, t + dt)
        u_star[-1, :] = u_lid
        u_star[0, :] = 0.0
        u_star[:, 0] = 0.0
        u_star[:, -1] = 0.0

        v_star[-1, :] = 0.0
        v_star[0, :] = 0.0
        v_star[:, 0] = 0.0
        v_star[:, -1] = 0.0

        # 4. Divergence of u* for Pressure Poisson RHS
        # div(u*) = du*/dx + dv*/dy
        div_u_star = np.zeros_like(u)
        div_u_star[1:-1, 1:-1] = (
            (u_star[1:-1, 2:] - u_star[1:-1, :-2]) / (2.0 * dx) +
            (v_star[2:, 1:-1] - v_star[:-2, 1:-1]) / (2.0 * dy)
        )

        rhs = (div_u_star / dt).flatten()
        rhs[0] = 0.0  # reference pressure at (0, 0)

        # 5. Solve Pressure Poisson Equation: Lap(p) = div(u*) / dt
        p_flat = self.poisson_lu.solve(rhs)
        p_new = p_flat.reshape((self.ny, self.nx))

        # 6. Velocity Corrector Step
        # u^{n+1} = u* - dt * dp/dx
        # v^{n+1} = v* - dt * dp/dy
        dp_dx = np.zeros_like(p_new)
        dp_dy = np.zeros_like(p_new)

        dp_dx[:, 1:-1] = (p_new[:, 2:] - p_new[:, :-2]) / (2.0 * dx)
        dp_dy[1:-1, :] = (p_new[2:, :] - p_new[:-2, :]) / (2.0 * dy)

        u_new = u_star - dt * dp_dx
        v_new = v_star - dt * dp_dy

        # Re-enforce exact boundary conditions
        u_new[-1, :] = u_lid
        u_new[0, :] = 0.0
        u_new[:, 0] = 0.0
        u_new[:, -1] = 0.0

        v_new[-1, :] = 0.0
        v_new[0, :] = 0.0
        v_new[:, 0] = 0.0
        v_new[:, -1] = 0.0

        self.u = u_new
        self.v = v_new
        self.p = p_new

    def simulate(
        self,
        t_total: float = 2.0,
        save_interval: float = 0.02,
        callback: Optional[Callable[[float, float], None]] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Runs the simulation up to t_total, recording snapshots every save_interval.
        Returns dictionary containing time array, coordinates, and (u, v, p) histories.
        """
        n_steps = int(np.round(t_total / self.dt))
        save_every = max(1, int(np.round(save_interval / self.dt)))

        time_list = []
        u_list = []
        v_list = []
        p_list = []

        # Record initial condition at t = 0
        t = 0.0
        time_list.append(t)
        u_list.append(self.u.copy())
        v_list.append(self.v.copy())
        p_list.append(self.p.copy())

        for step_idx in range(1, n_steps + 1):
            self.step(t)
            t += self.dt

            if step_idx % save_every == 0 or step_idx == n_steps:
                time_list.append(t)
                u_list.append(self.u.copy())
                v_list.append(self.v.copy())
                p_list.append(self.p.copy())

            if callback and step_idx % (save_every * 5) == 0:
                callback(t, t_total)

        return {
            "times": np.array(time_list),
            "x": self.x,
            "y": self.y,
            "u": np.array(u_list),   # shape: (n_snapshots, ny, nx)
            "v": np.array(v_list),   # shape: (n_snapshots, ny, nx)
            "p": np.array(p_list),   # shape: (n_snapshots, ny, nx)
            "reynolds": self.reynolds,
        }

