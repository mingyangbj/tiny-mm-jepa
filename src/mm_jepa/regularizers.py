"""Demand regularizers (SIGReg, VICReg) and Supply And Demand Loss (SADL).

Faithfully implements the Demand-Supply Geometry formulation from:
  "SADL: On the Demand-Supply Geometry of Representation Collapse"
  (Sun et al., arXiv:2611.21596, https://github.com/zju3dv/SADL)

Key equation (reference_excitation_free_energy mode):
  q_reg = clip(1 - D(Z) / D(0), 0, 1)
  q_exc = C_exc(sg(Z))
  q     = q_reg^(1 - alpha) * q_exc^alpha          (alpha = 0.5 -> sqrt(q_reg * q_exc))
  k     = min(C_exc(H), C_tr(H, sg(Z)))
  S(H, sg(Z)) = [log(q + eps) - log(k + eps)]_+^2

Uses Cholesky log-determinant (2 * sum log diag(L)) for SPD matrices so the
exact computation runs natively on Apple Silicon MPS, CUDA, and CPU without
CPU fallback.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F


def _to_flat_2d(x: torch.Tensor) -> torch.Tensor:
    """Flatten [N, D] or [B, T, D] into [N_total, D] in float32."""
    if x.ndim == 2:
        return x.float()
    if x.ndim == 3:
        return x.reshape(-1, x.size(-1)).float()
    raise ValueError(f"Expected 2D or 3D tensor, got shape {tuple(x.shape)}")


def _spd_logdet(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Exact log-determinant of a symmetric positive definite matrix via Cholesky.

    Mathematically identical to slogdet(matrix)[1] for SPD matrices while
    supporting autograd natively across CPU, CUDA, and Apple Silicon MPS.
    """
    n = matrix.size(-1)
    sym = 0.5 * (matrix + matrix.transpose(-1, -2))
    try:
        chol = torch.linalg.cholesky(sym)
    except RuntimeError:
        eye = torch.eye(n, device=sym.device, dtype=sym.dtype)
        chol = torch.linalg.cholesky(sym + jitter * eye)
    return 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1).clamp_min(1e-12)).sum(dim=-1)


def _safe_cholesky(matrix: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
    """Cholesky factor with tiny diagonal fallback for numerical safety."""
    sym = 0.5 * (matrix + matrix.transpose(-1, -2))
    try:
        return torch.linalg.cholesky(sym)
    except RuntimeError:
        eye = torch.eye(sym.size(-1), device=sym.device, dtype=sym.dtype)
        return torch.linalg.cholesky(sym + jitter * eye)


def relative_excitation_capacity(
    values: torch.Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-SNR excitation capacity C_exc(V) relative to total uncentered energy.

    Let A(V) = Cov(V) / max(E[V^2], eps).
    Its mean eigenvalue is the centered energy fraction (how much feature energy
    comes from sample-to-sample variation rather than a shared mean vector).
    BatchNorm projectors subtract the shared mean, hiding mean-dominated collapse
    from Z-space regularizers; normalizing Cov(H) by E[H^2] exposes it directly.
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    flat = _to_flat_2d(values)
    if flat.size(0) < 2:
        raise ValueError("Relative excitation capacity requires at least 2 samples")
    centered = flat - flat.mean(dim=0, keepdim=True)
    covariance = (centered.T @ centered) / float(flat.size(0))
    total_energy = flat.square().mean().clamp_min(eps)
    rel_cov = covariance / total_energy
    dim = rel_cov.size(0)
    eye = torch.eye(dim, device=rel_cov.device, dtype=rel_cov.dtype)
    logdet = _spd_logdet(eye + snr * rel_cov)
    maximum = dim * math.log1p(snr)
    capacity = (logdet / maximum).clamp(0.0, 1.0)
    centered_energy_fraction = (covariance.diagonal().mean() / total_energy).clamp(0.0, 1.0)
    return capacity, centered_energy_fraction


def canonical_capacity_fraction(
    h: torch.Tensor,
    z: torch.Tensor,
    *,
    ridge: float = 1e-3,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-SNR transmission capacity C_tr(H, Z) via regularized CCA.

    Measures how faithfully variation in encoder output H reaches projector
    output Z. The relative ridge participates in autograd so scaling H uniformly
    does not introduce a spurious radial inflation gradient.
    """
    if not 0.0 < ridge < 1.0 or snr <= 0 or eps <= 0:
        raise ValueError("Invalid canonical capacity parameters")
    h_flat = _to_flat_2d(h)
    z_flat = _to_flat_2d(z)
    if h_flat.size(0) != z_flat.size(0):
        raise ValueError(
            f"Aligned samples required: got {h_flat.size(0)} vs {z_flat.size(0)}"
        )
    if h_flat.size(0) < 2:
        raise ValueError("Canonical capacity requires at least 2 samples")

    hc = h_flat - h_flat.mean(dim=0, keepdim=True)
    zc = z_flat - z_flat.mean(dim=0, keepdim=True)
    n = float(hc.size(0))

    cov_h = (hc.T @ hc) / n
    cov_z = (zc.T @ zc) / n
    cov_hz = (hc.T @ zc) / n

    # Relative ridge MUST stay connected to autograd for H (exact SADL detail).
    scale_h = cov_h.diagonal().mean().clamp_min(eps)
    scale_z = cov_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(hc.size(1), device=hc.device, dtype=hc.dtype)
    eye_z = torch.eye(zc.size(1), device=zc.device, dtype=zc.dtype)

    chol_h = _safe_cholesky(cov_h + ridge * scale_h * eye_h)
    chol_z = _safe_cholesky(cov_z + ridge * scale_z * eye_z)

    left = torch.linalg.solve_triangular(chol_h, cov_hz, upper=False)
    canonical = torch.linalg.solve_triangular(chol_z, left.T, upper=False).T

    if canonical.size(0) <= canonical.size(1):
        gram = canonical @ canonical.T
    else:
        gram = canonical.T @ canonical

    rank = gram.size(0)
    eye_r = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    logdet = _spd_logdet(eye_r + snr * gram)
    maximum = rank * math.log1p(snr)
    fraction = (logdet / maximum).clamp(0.0, 1.0)

    with torch.no_grad():
        mean_power = gram.diagonal().mean().clamp(0.0, 1.0)
    return fraction, mean_power


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer (Epps-Pulley characteristic test).

    Matches 1D random projections of Z to N(0, 1) via trapezoidal quadrature of
    the empirical characteristic function on [0, 3].
    """

    def __init__(self, knots: int = 17, num_proj: int = 512) -> None:
        super().__init__()
        if knots < 2 or num_proj < 1:
            raise ValueError("knots >= 2 and num_proj >= 1 required")
        self.num_proj = int(num_proj)
        t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
        dt = 3.0 / float(knots - 1)
        weights = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        phi = torch.exp(-0.5 * t.square())
        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Handle [B, D] as [1, B, D] and [B, T, D] as [T, B, D] so the Epps-Pulley
        # statistic ALWAYS averages across batch dimension B (identical scale across modalities).
        z32 = z.float()
        if z32.ndim == 2:
            z32 = z32.unsqueeze(0)  # [1, B, D]
        elif z32.ndim == 3:
            z32 = z32.transpose(0, 1)  # [B, T, D] -> [T, B, D]
        else:
            raise ValueError(f"SIGReg expects 2D or 3D tensor, got {tuple(z.shape)}")

        batch_size = z32.size(1)
        dim = z32.size(2)
        if batch_size < 2:
            raise ValueError("SIGReg requires batch size >= 2")
        directions = torch.randn(dim, self.num_proj, device=z32.device, dtype=torch.float32)
        directions = directions / directions.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8)

        # proj: [T, B, K], x_t: [T, B, K, knots]
        proj = z32 @ directions
        x_t = proj.unsqueeze(-1) * self.t
        err = (x_t.cos().mean(dim=1) - self.phi).square() + x_t.sin().mean(dim=1).square()
        statistic = (err @ self.weights) * float(batch_size)
        return statistic.mean().to(dtype=z.dtype)


class VICRegDemand(nn.Module):
    """VICReg Variance + Covariance Demand Regularizer for comparison with SIGReg."""

    def __init__(
        self,
        var_weight: float = 1.0,
        cov_weight: float = 0.25,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.var_weight = float(var_weight)
        self.cov_weight = float(cov_weight)
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        flat = _to_flat_2d(z)
        n, d = flat.shape
        std = torch.sqrt(flat.var(dim=0, unbiased=False) + self.eps)
        var_loss = F.relu(self.gamma - std).mean()

        centered = flat - flat.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / max(1.0, float(n - 1))
        off_diag = cov - torch.diag(cov.diagonal())
        cov_loss = off_diag.square().sum() / float(d)
        return (self.var_weight * var_loss + self.cov_weight * cov_loss).to(dtype=z.dtype)


class SADLRegularizer(nn.Module):
    """Supply And Demand Loss (SADL) anti-collapse regularizer for JEPA.

    Wraps any Demand Regularizer D(Z) (such as SIGReg or VICReg) and adds a
    one-sided Supply Regularizer S(H, sg(Z)) directly on the encoder output H:

      L_reg = lambda_D * D(Z) + lambda_S * [log(q + eps) - log(k + eps)]_+^2

    Properties verified mathematically and empirically:
      1. Zero extra trainable parameters and zero architectural changes.
      2. Strictly zero penalty when encoder supply k >= projector demand q.
      3. Stop-gradient on Z routes supply gradients strictly to the encoder H.
      4. Scale-invariant and orthogonal-invariant relative excitation exposes
         mean-dominated hidden collapse behind BatchNorm projectors.
    """

    def __init__(
        self,
        demand_regularizer: nn.Module | None = None,
        *,
        demand_kind: Literal["sigreg", "vicreg"] = "sigreg",
        demand_weight: float = 0.05,
        sadl_weight: float = 0.05,
        ridge: float = 1e-3,
        snr: float = 9.0,
        demand_alpha: float = 0.5,
        eps: float = 1e-6,
        num_proj: int = 512,
    ) -> None:
        super().__init__()
        if demand_regularizer is None:
            if demand_kind == "sigreg":
                demand_regularizer = SIGReg(num_proj=num_proj)
            elif demand_kind == "vicreg":
                demand_regularizer = VICRegDemand()
            else:
                raise ValueError(f"Unknown demand_kind: {demand_kind}")
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError("demand_alpha must lie in [0, 1]")

        self.demand_regularizer = demand_regularizer
        self.demand_weight = float(demand_weight)
        self.sadl_weight = float(sadl_weight)
        self.ridge = float(ridge)
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)
        self._cached_d0_shape: tuple[int, ...] | None = None
        self.register_buffer("_d0", torch.tensor(float("nan"), dtype=torch.float32), persistent=False)

    def _complete_collapse_reference(self, z: torch.Tensor) -> torch.Tensor:
        """Compute D(0) without disturbing training RNG state.

        Recomputes if batch size / shape changes because SIGReg scales with N.
        """
        shape = tuple(z.shape)
        if (
            self._cached_d0_shape == shape
            and bool(torch.isfinite(self._d0).detach())
            and bool((self._d0 > self.eps).detach())
        ):
            return self._d0

        with torch.no_grad():
            cpu_rng = torch.get_rng_state()
            zeros = torch.zeros(shape, device=z.device, dtype=torch.float32)
            ref = self.demand_regularizer(zeros).float().reshape(())
            torch.set_rng_state(cpu_rng)

        if not bool(torch.isfinite(ref).detach()) or not bool((ref > self.eps).detach()):
            raise ValueError(f"Demand regularizer D(0) must be finite positive, got {ref.item()}")
        self._d0 = ref.detach().to(device=z.device, dtype=torch.float32)
        self._cached_d0_shape = shape
        return self._d0

    def forward(
        self,
        h: torch.Tensor,
        z: torch.Tensor,
        *,
        enable_sadl: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compute Demand + SADL Supply loss and full geometry diagnostics.

        Args:
            h: Raw encoder representation before projector, shape [N, D_h] or [B, T, D_h].
            z: Projected representation after projector (e.g. with BatchNorm), shape [N, D_z] or [B, T, D_z].
            enable_sadl: When False, computes pure Demand Regularizer while still
                logging demand/supply diagnostics (useful for clean ablations).
        """
        demand_loss = self.demand_regularizer(z)
        d0 = self._complete_collapse_reference(z)

        # Detached demand capacity q = q_reg^(1 - alpha) * q_exc^alpha
        with torch.no_grad():
            q_reg = (1.0 - demand_loss.float() / d0).clamp(0.0, 1.0)
            q_exc, z_centered_frac = relative_excitation_capacity(
                z.detach(), snr=self.snr, eps=self.eps
            )
            q_demand = q_reg.pow(1.0 - self.demand_alpha) * q_exc.pow(self.demand_alpha)

        # Encoder supply capacity k = min(k_exc(H), k_tr(H, sg(Z)))
        if enable_sadl and self.sadl_weight > 0.0:
            k_exc, h_centered_frac = relative_excitation_capacity(
                h, snr=self.snr, eps=self.eps
            )
            k_tr, mean_cca_power = canonical_capacity_fraction(
                h, z.detach(), ridge=self.ridge, snr=self.snr, eps=self.eps
            )
            k_supply = torch.minimum(k_exc, k_tr)
            capacity_gap = F.relu(
                torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps)
            )
            supply_loss = capacity_gap.square()
        else:
            with torch.no_grad():
                k_exc, h_centered_frac = relative_excitation_capacity(
                    h.detach(), snr=self.snr, eps=self.eps
                )
                k_tr, mean_cca_power = canonical_capacity_fraction(
                    h.detach(), z.detach(), ridge=self.ridge, snr=self.snr, eps=self.eps
                )
                k_supply = torch.minimum(k_exc, k_tr)
                capacity_gap = F.relu(
                    torch.log(q_demand + self.eps) - torch.log(k_supply + self.eps)
                )
            supply_loss = demand_loss.new_zeros(())

        weighted_demand = self.demand_weight * demand_loss
        weighted_supply = (self.sadl_weight * supply_loss) if enable_sadl else demand_loss.new_zeros(())
        total_loss = weighted_demand + weighted_supply

        return {
            "loss": total_loss,
            "demand_loss": demand_loss.detach(),
            "supply_loss": supply_loss.detach(),
            "weighted_demand": weighted_demand.detach(),
            "weighted_supply": weighted_supply.detach(),
            "q_demand": q_demand.detach(),
            "q_reg": q_reg.detach(),
            "q_exc": q_exc.detach(),
            "k_supply": k_supply.detach(),
            "k_exc": k_exc.detach(),
            "k_tr": k_tr.detach(),
            "capacity_gap": capacity_gap.detach(),
            "sadl_active": (capacity_gap > 0).float().detach(),
            "h_centered_energy_frac": h_centered_frac.detach(),
            "z_centered_energy_frac": z_centered_frac.detach(),
            "cca_mean_power": mean_cca_power.detach(),
        }
