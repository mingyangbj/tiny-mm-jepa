"""Unit tests verifying SADL mathematical guarantees and MultimodalJEPA end-to-end steps."""

from __future__ import annotations

from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mm_jepa.data import MultimodalSceneDataset, SceneWorldConfig
from mm_jepa.model import MultimodalJEPA, MultimodalJEPAConfig
from mm_jepa.regularizers import (
    SADLRegularizer,
    _spd_logdet,
    canonical_capacity_fraction,
    relative_excitation_capacity,
)


def test_spd_logdet_matches_slogdet() -> None:
    torch.manual_seed(0)
    x = torch.randn(128, 32, requires_grad=True)
    m = (x.T @ x) / 128.0 + 0.1 * torch.eye(32)
    val_ref = torch.linalg.slogdet(m)[1]
    val_ref.backward()
    g_ref = x.grad.clone()

    x2 = x.detach().clone().requires_grad_(True)
    m2 = (x2.T @ x2) / 128.0 + 0.1 * torch.eye(32)
    val_chol = _spd_logdet(m2)
    val_chol.backward()
    g_chol = x2.grad.clone()

    assert abs(val_ref.item() - val_chol.item()) < 1e-5
    assert (g_ref - g_chol).abs().max().item() < 1e-5


def test_sadl_exposes_hidden_bn_collapse_and_routes_grad_only_to_h() -> None:
    """Core SADL theorem: mean-dominated H looks healthy after BN projector, yet SADL catches it."""
    torch.manual_seed(7)
    n, d = 256, 32
    shared_mean = torch.randn(1, d) * 10.0  # shared component dominates >99.9% energy
    tiny_variation = torch.randn(n, d) * 0.01
    h = (shared_mean + tiny_variation).detach().requires_grad_(True)

    # BatchNorm strips the shared mean and rescales tiny noise to unit variance!
    bn = nn.BatchNorm1d(d, affine=False)
    z_from_bn = bn(h)
    z = z_from_bn.detach().requires_grad_(True)

    sadl = SADLRegularizer(demand_kind="sigreg", demand_weight=0.05, sadl_weight=1.0)
    out = sadl(h, z, enable_sadl=True)

    # Z looks healthy (high q_exc & z centered energy ~ 1), while H has collapsed (< 1e-4 energy in variation)
    assert out["z_centered_energy_frac"].item() > 0.95
    assert out["h_centered_energy_frac"].item() < 1e-3
    assert out["q_demand"].item() > 0.5
    assert out["k_exc"].item() < 0.05
    assert out["capacity_gap"].item() > 1.0
    assert out["sadl_active"].item() == 1.0

    # Verify stop-gradient on Z: supply loss must give nonzero grad to H and ZERO grad to Z
    sadl_pure = SADLRegularizer(demand_kind="sigreg", demand_weight=0.0, sadl_weight=1.0)
    out_pure = sadl_pure(h, z, enable_sadl=True)
    out_pure["loss"].backward()
    assert h.grad is not None and h.grad.norm().item() > 0.0
    assert z.grad is None or z.grad.abs().max().item() == 0.0


def test_sadl_one_sided_inactive_when_supply_meets_demand() -> None:
    """When encoder supply k >= projector demand q, SADL loss must be strictly 0."""
    torch.manual_seed(11)
    h = torch.randn(512, 32, requires_grad=True)
    # Shifted Z has lower realized demand (q ~ 0.80) than isotropic H supply (k ~ 0.99)
    z = (h + 0.5).detach().clone()
    sadl = SADLRegularizer(demand_kind="sigreg", demand_weight=0.05, sadl_weight=1.0)
    out = sadl(h, z, enable_sadl=True)
    assert out["k_supply"].item() > out["q_demand"].item()
    assert out["supply_loss"].item() == 0.0
    assert out["sadl_active"].item() == 0.0

    # At complete output collapse (Z == 0), demand q == 0 so SADL stays inactive
    z_zero = torch.zeros_like(h)
    out_zero = sadl(h, z_zero, enable_sadl=True)
    assert out_zero["q_demand"].item() == 0.0
    assert out_zero["supply_loss"].item() == 0.0


def test_sadl_scale_invariance() -> None:
    torch.manual_seed(3)
    h = torch.randn(256, 32) + 0.5
    z = torch.randn(256, 32)
    k1, f1 = relative_excitation_capacity(h)
    k2, f2 = relative_excitation_capacity(h * 100.0)
    tr1, _ = canonical_capacity_fraction(h, z)
    tr2, _ = canonical_capacity_fraction(h * 100.0, z * 0.01)
    assert abs(k1.item() - k2.item()) < 1e-5
    assert abs(f1.item() - f2.item()) < 1e-5
    assert abs(tr1.item() - tr2.item()) < 1e-5


def test_sigreg_handles_3d_batch_time_tensor() -> None:
    """Ensure [B, T, D] tensors average over all B*T samples so isotropic Gaussian gives q_demand > 0.9."""
    torch.manual_seed(5)
    h = torch.randn(128, 2, 48)
    z = torch.randn(128, 2, 48)
    sadl = SADLRegularizer(demand_kind="sigreg", demand_weight=0.05, sadl_weight=0.1)
    out = sadl(h, z, enable_sadl=True)
    assert out["q_reg"].item() > 0.95, f"Expected q_reg > 0.95, got {out['q_reg'].item()}"
    assert out["q_demand"].item() > 0.90, f"Expected q_demand > 0.90, got {out['q_demand'].item()}"


def test_multimodal_jepa_forward_backward_all_modes() -> None:
    ds = MultimodalSceneDataset(SceneWorldConfig(num_samples=64, seed=1))
    batch = {k: torch.stack([ds[i][k] for i in range(32)], dim=0) for k in ds[0]}
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    batch_dev = {k: v.to(device) for k, v in batch.items()}

    for cfg in (
        MultimodalJEPAConfig(scale="small", enable_demand_reg=False, enable_sadl=False),
        MultimodalJEPAConfig(scale="small", enable_demand_reg=True, enable_sadl=False),
        MultimodalJEPAConfig(scale="small", enable_demand_reg=True, enable_sadl=True, demand_kind="sigreg"),
        MultimodalJEPAConfig(scale="small", enable_demand_reg=True, enable_sadl=True, demand_kind="vicreg"),
        MultimodalJEPAConfig(scale="small", active_modalities=("vision",), enable_cross_modal=False),
    ):
        model = MultimodalJEPA(cfg).to(device)
        loss, metrics = model.forward_loss(batch_dev)
        assert torch.isfinite(loss), f"Non-finite loss for {cfg}"
        loss.backward()
        grad_norm = sum(p.grad.norm().item() for p in model.parameters() if p.grad is not None)
        assert grad_norm > 0.0
        assert "total_loss" in metrics


if __name__ == "__main__":
    tests = [
        test_spd_logdet_matches_slogdet,
        test_sadl_exposes_hidden_bn_collapse_and_routes_grad_only_to_h,
        test_sadl_one_sided_inactive_when_supply_meets_demand,
        test_sadl_scale_invariance,
        test_sigreg_handles_3d_batch_time_tensor,
        test_multimodal_jepa_forward_backward_all_modes,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed!")
