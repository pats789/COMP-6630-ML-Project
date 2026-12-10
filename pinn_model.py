"""
Physics-Informed Neural Network (PINN) for 2D Time-Dependent Navier-Stokes Flow
Input:  (x, y, t)
Output: (u, v) [and optional latent p for velocity-pressure formulation]
Loss:   Data Loss (from PTV particles) + Navier-Stokes Physics Loss
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional


class NavierStokesPINN(nn.Module):
    """
    PINN architecture for 2D unsteady incompressible Navier-Stokes:
        Input:  (x, y, t) in R^3
        Output: (u, v) in R^2 (and optional latent pressure p)
    """

    def __init__(
        self,
        layers: Tuple[int, ...] = (3, 64, 64, 64, 64, 64, 2),
        activation: str = "tanh",
        reynolds: float = 100.0,
        include_pressure: bool = True,
        x_bounds: Tuple[float, float] = (0.0, 1.0),
        y_bounds: Tuple[float, float] = (0.0, 1.0),
        t_bounds: Tuple[float, float] = (0.0, 1.0),
    ):
        """
        Parameters:
            layers: Architecture layer dimensions (default: 3 inputs -> hidden layers -> 2 or 3 outputs)
            activation: Activation function ('tanh' or 'silu' / 'swish', which are C^infinity)
            reynolds: Reynolds number Re = U_0 * L / nu
            include_pressure: If True, model internally predicts latent p alongside (u, v)
                              to enforce primitive Navier-Stokes momentum residuals.
                              If False, model predicts only (u, v) and enforces the
                              pressure-free vorticity-transport Navier-Stokes residual.
            x_bounds, y_bounds, t_bounds: Coordinate boundaries for input normalization to [-1, 1].
        """
        super().__init__()
        self.reynolds = reynolds
        self.nu = 1.0 / reynolds
        self.include_pressure = include_pressure

        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.t_min, self.t_max = t_bounds

        # Output dimension: 3 if include_pressure else 2
        out_dim = 3 if include_pressure else 2

        # Select activation function
        if activation.lower() == "tanh":
            act_fn = nn.Tanh
        elif activation.lower() in ("silu", "swish"):
            act_fn = nn.SiLU
        elif activation.lower() == "gelu":
            act_fn = nn.GELU
        else:
            raise ValueError(f"Unsupported activation: {activation}. Choose 'tanh' or 'silu'.")

        # Build fully connected MLP with Xavier initialization
        net_layers = []
        hidden_dims = list(layers[1:-1])

        # Input layer: (x, y, t) -> first hidden
        in_dim = layers[0]
        prev_dim = in_dim
        for h_dim in hidden_dims:
            linear = nn.Linear(prev_dim, h_dim)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            net_layers.append(linear)
            net_layers.append(act_fn())
            prev_dim = h_dim

        # Final output layer
        out_layer = nn.Linear(prev_dim, out_dim)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        net_layers.append(out_layer)

        self.network = nn.Sequential(*net_layers)

    def normalize_inputs(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Normalizes physical coordinates to [-1, 1] for balanced neural network training.
        """
        x_norm = 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0
        y_norm = 2.0 * (y - self.y_min) / (self.y_max - self.y_min) - 1.0
        t_norm = 2.0 * (t - self.t_min) / (self.t_max - self.t_min) - 1.0
        return torch.cat([x_norm, y_norm, t_norm], dim=-1)

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass: (x, y, t) -> (u, v) and optional latent p.
        x, y, t should each have shape (N, 1).
        """
        inputs = self.normalize_inputs(x, y, t)
        out = self.network(inputs)

        u = out[:, 0:1]
        v = out[:, 1:2]
        p = out[:, 2:3] if self.include_pressure else None
        return u, v, p

    def predict_velocity(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Clean evaluation method returning strictly velocity (u, v) for user inference.
        """
        u, v, _ = self.forward(x, y, t)
        return u, v

    def compute_navier_stokes_residuals(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Computes the physics residuals of the 2D unsteady incompressible Navier-Stokes equations
        using PyTorch automatic differentiation (torch.autograd.grad).

        Returns:
            Dictionary containing PDE residuals:
            - If include_pressure=True:
                'r_u':    du/dt + u*du/dx + v*du/dy + dp/dx - nu*(d2u/dx2 + d2u/dy2)
                'r_v':    dv/dt + u*dv/dx + v*dv/dy + dp/dy - nu*(d2v/dx2 + d2v/dy2)
                'r_cont': du/dx + dv/dy
            - If include_pressure=False (Vorticity-Transport formulation):
                'r_vort': domega/dt + u*domega/dx + v*domega/dy - nu*(d2omega/dx2 + d2omega/dy2)
                'r_cont': du/dx + dv/dy
        """
        # Ensure inputs require gradients for autograd
        for tensor in (x, y, t):
            if not tensor.requires_grad:
                tensor.requires_grad_(True)

        u, v, p = self.forward(x, y, t)
        nu = self.nu

        # 1. First-order spatial and temporal gradients of u
        grad_u = torch.autograd.grad(
            u, [x, y, t],
            grad_outputs=torch.ones_like(u),
            create_graph=True,
            retain_graph=True,
        )
        u_x, u_y, u_t = grad_u[0], grad_u[1], grad_u[2]

        # 2. First-order spatial and temporal gradients of v
        grad_v = torch.autograd.grad(
            v, [x, y, t],
            grad_outputs=torch.ones_like(v),
            create_graph=True,
            retain_graph=True,
        )
        v_x, v_y, v_t = grad_v[0], grad_v[1], grad_v[2]

        # Incompressibility / Continuity residual: div(u) = u_x + v_y = 0
        r_cont = u_x + v_y

        if self.include_pressure:
            # 3. Second-order spatial derivatives of u
            u_xx = torch.autograd.grad(
                u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True, retain_graph=True
            )[0]
            u_yy = torch.autograd.grad(
                u_y, y, grad_outputs=torch.ones_like(u_y), create_graph=True, retain_graph=True
            )[0]

            # 4. Second-order spatial derivatives of v
            v_xx = torch.autograd.grad(
                v_x, x, grad_outputs=torch.ones_like(v_x), create_graph=True, retain_graph=True
            )[0]
            v_yy = torch.autograd.grad(
                v_y, y, grad_outputs=torch.ones_like(v_y), create_graph=True, retain_graph=True
            )[0]

            # 5. Pressure gradients
            grad_p = torch.autograd.grad(
                p, [x, y],
                grad_outputs=torch.ones_like(p),
                create_graph=True,
                retain_graph=True,
            )
            p_x, p_y = grad_p[0], grad_p[1]

            # Momentum equation residuals (Navier-Stokes)
            # r_u = u_t + u*u_x + v*u_y + p_x - nu*(u_xx + u_yy) = 0
            # r_v = v_t + u*v_x + v*v_y + p_y - nu*(v_xx + v_yy) = 0
            r_u = u_t + (u * u_x + v * u_y) + p_x - nu * (u_xx + u_yy)
            r_v = v_t + (u * v_x + v * v_y) + p_y - nu * (v_xx + v_yy)

            return {
                "r_u": r_u,
                "r_v": r_v,
                "r_cont": r_cont,
                "u": u,
                "v": v,
                "p": p,
            }

        else:
            # Pressure-Free Vorticity-Transport Navier-Stokes Formulation
            # omega = v_x - u_y
            omega = v_x - u_y

            # Gradients of vorticity: omega_x, omega_y, omega_t
            grad_omega = torch.autograd.grad(
                omega, [x, y, t],
                grad_outputs=torch.ones_like(omega),
                create_graph=True,
                retain_graph=True,
            )
            omega_x, omega_y, omega_t = grad_omega[0], grad_omega[1], grad_omega[2]

            # Second derivatives of vorticity: omega_xx, omega_yy
            omega_xx = torch.autograd.grad(
                omega_x, x, grad_outputs=torch.ones_like(omega_x), create_graph=True, retain_graph=True
            )[0]
            omega_yy = torch.autograd.grad(
                omega_y, y, grad_outputs=torch.ones_like(omega_y), create_graph=True, retain_graph=True
            )[0]

            # Vorticity transport equation:
            # r_vort = omega_t + u*omega_x + v*omega_y - nu*(omega_xx + omega_yy) = 0
            r_vort = omega_t + (u * omega_x + v * omega_y) - nu * (omega_xx + omega_yy)

            return {
                "r_vort": r_vort,
                "r_cont": r_cont,
                "omega": omega,
                "u": u,
                "v": v,
            }

