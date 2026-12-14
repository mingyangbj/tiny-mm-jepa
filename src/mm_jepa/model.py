"""Multimodal Mutual-Learning JEPA with SADL anti-collapse regularization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import nn
import torch.nn.functional as F

from mm_jepa.encoders import BNProjector, SensorEncoder, TextEncoder, VisionEncoder
from mm_jepa.predictor import ConditionalJEPAPredictor
from mm_jepa.regularizers import SADLRegularizer


SCALE_PRESETS: dict[str, dict[str, int]] = {
    "small": {
        "embed_dim": 64,
        "latent_dim": 48,
        "vision_depth": 2,
        "aux_depth": 1,
        "pred_depth": 2,
        "pred_hidden": 128,
        "num_heads": 4,
    },
    "medium": {
        "embed_dim": 128,
        "latent_dim": 64,
        "vision_depth": 3,
        "aux_depth": 2,
        "pred_depth": 3,
        "pred_hidden": 192,
        "num_heads": 4,
    },
    "large": {
        "embed_dim": 192,
        "latent_dim": 96,
        "vision_depth": 4,
        "aux_depth": 3,
        "pred_depth": 4,
        "pred_hidden": 256,
        "num_heads": 6,
    },
}


@dataclass
class MultimodalJEPAConfig:
    scale: Literal["small", "medium", "large"] = "medium"
    active_modalities: tuple[str, ...] = ("vision", "text", "sensor")
    enable_temporal: bool = True
    enable_cross_modal: bool = True
    enable_demand_reg: bool = True
    enable_sadl: bool = True
    demand_kind: Literal["sigreg", "vicreg"] = "sigreg"
    demand_weight: float = 0.05
    sadl_weight: float = 0.05
    world_loss_weight: float = 1.0
    cross_modal_weight: float = 1.0
    use_batchnorm_projector: bool = True
    detach_pred_target: bool = False
    sadl_snr: float = 9.0
    sadl_ridge: float = 1e-3
    sadl_demand_alpha: float = 0.5
    sigreg_num_proj: int = 512
    image_size: int = 32
    seq_len: int = 16
    signal_channels: int = 4
    signal_len: int = 32
    # Optional explicit overrides (if None, taken from SCALE_PRESETS[scale])
    embed_dim: int | None = None
    latent_dim: int | None = None

    def resolved_dims(self) -> dict[str, int]:
        preset = dict(SCALE_PRESETS[self.scale])
        if self.embed_dim is not None:
            preset["embed_dim"] = self.embed_dim
        if self.latent_dim is not None:
            preset["latent_dim"] = self.latent_dim
        return preset


class MultimodalJEPA(nn.Module):
    """End-to-end Multimodal Mutual-Learning JEPA with SADL anti-collapse.

    Architecture:
      1. Modality encoders E_m(x_m) -> raw representation H_m (Vision ViT, Text Transformer, Sensor 1D-ViT).
      2. BatchNorm projectors P_m(H_m) -> shared JEPA latent space Z_m.
      3. Unified Conditional JEPA Predictor predicting:
         - Temporal physical world dynamics: (Z_{V_t}, a_t) -> Z_{V_{t+1}}
         - Bidirectional cross-modal targets: Z_m -> Z_n for all ordered pairs m != n.
      4. Per-modality Demand Regularizer D(Z_m) (SIGReg/VICReg) + SADL Supply Regularizer
         S(H_m, sg(Z_m)) preventing hidden encoder collapse behind BatchNorm projectors.
    """

    def __init__(self, cfg: MultimodalJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        dims = cfg.resolved_dims()
        self.embed_dim = dims["embed_dim"]
        self.latent_dim = dims["latent_dim"]
        self.active_modalities = tuple(cfg.active_modalities)

        self.encoders = nn.ModuleDict()
        self.projectors = nn.ModuleDict()

        if "vision" in self.active_modalities:
            self.encoders["vision"] = VisionEncoder(
                image_size=cfg.image_size,
                patch_size=4,
                embed_dim=self.embed_dim,
                depth=dims["vision_depth"],
                num_heads=dims["num_heads"],
            )
            self.projectors["vision"] = BNProjector(
                self.embed_dim, self.latent_dim, use_batchnorm=cfg.use_batchnorm_projector
            )

        if "text" in self.active_modalities:
            self.encoders["text"] = TextEncoder(
                max_len=cfg.seq_len,
                embed_dim=self.embed_dim,
                depth=dims["aux_depth"],
                num_heads=dims["num_heads"],
            )
            self.projectors["text"] = BNProjector(
                self.embed_dim, self.latent_dim, use_batchnorm=cfg.use_batchnorm_projector
            )

        if "sensor" in self.active_modalities:
            self.encoders["sensor"] = SensorEncoder(
                in_channels=cfg.signal_channels,
                signal_len=cfg.signal_len,
                patch_len=2,
                embed_dim=self.embed_dim,
                depth=dims["aux_depth"],
                num_heads=dims["num_heads"],
            )
            self.projectors["sensor"] = BNProjector(
                self.embed_dim, self.latent_dim, use_batchnorm=cfg.use_batchnorm_projector
            )

        self.predictor = ConditionalJEPAPredictor(
            latent_dim=self.latent_dim,
            hidden_dim=dims["pred_hidden"],
            depth=dims["pred_depth"],
            action_dim=2,
            num_modalities=3,
        )

        self.regularizers = nn.ModuleDict(
            {
                m: SADLRegularizer(
                    demand_kind=cfg.demand_kind,
                    demand_weight=cfg.demand_weight,
                    sadl_weight=cfg.sadl_weight,
                    ridge=cfg.sadl_ridge,
                    snr=cfg.sadl_snr,
                    demand_alpha=cfg.sadl_demand_alpha,
                    num_proj=cfg.sigreg_num_proj,
                )
                for m in self.active_modalities
            }
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode(self, modality: str, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode modality input into (raw encoder H, projected latent Z)."""
        h = self.encoders[modality](x)
        z = self.projectors[modality](h)
        return h, z

    def predict(
        self,
        z_src: torch.Tensor,
        src_mod: str,
        dst_mod: str,
        action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.predictor(z_src, src_mod, dst_mod, action=action)

    def forward_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        """Full multimodal JEPA + SADL training step.

        Each active modality performs:
          1. Intra-modal predictive JEPA (strips modality-specific input noise):
             - Vision: (Z_{V_t}, a_t) -> Z_{V_{t+1}}
             - Sensor: (Z_{A_t}, a_t) -> Z_{A_{t+1}}
             - Text:   Z_{T_view1} <-> Z_{T_view2} (paraphrase / masked view prediction)
          2. Bidirectional cross-modal mutual prediction: Z_m -> Z_n for all m != n.
          3. Per-modality Demand (SIGReg/VICReg) + SADL Supply regularization on (H_m, Z_m).
        """
        h_map: dict[str, torch.Tensor] = {}
        z_map: dict[str, torch.Tensor] = {}
        h_reg_map: dict[str, torch.Tensor] = {}
        z_reg_map: dict[str, torch.Tensor] = {}
        z_pair_map: dict[str, torch.Tensor] = {}

        # 1. Encode all active modalities (joint batch shares one BN population across paired views)
        paired_keys = {
            "vision": "vision_next",
            "sensor": "sensor_next",
            "text": "text_view2",
        }
        for mod in self.active_modalities:
            p_key = paired_keys[mod]
            if self.cfg.enable_temporal and p_key in batch:
                b = batch[mod].size(0)
                cat_in = torch.cat([batch[mod], batch[p_key]], dim=0)
                h_cat, z_cat = self.encode(mod, cat_in)
                h_0, h_1 = h_cat[:b], h_cat[b:]
                z_0, z_1 = z_cat[:b], z_cat[b:]
                h_map[mod] = h_0
                z_map[mod] = z_0
                z_pair_map[mod] = z_1
                h_reg_map[mod] = torch.stack([h_0, h_1], dim=1)  # [B, 2, D]
                z_reg_map[mod] = torch.stack([z_0, z_1], dim=1)  # [B, 2, D]
            else:
                h_0, z_0 = self.encode(mod, batch[mod])
                h_map[mod] = h_0
                z_map[mod] = z_0
                h_reg_map[mod] = h_0
                z_reg_map[mod] = z_0

        zero = next(iter(z_map.values())).new_zeros(())

        # 2. Intra-Modal Predictive JEPA Losses (World Dynamics + Paraphrase Invariance)
        intra_losses = []
        if self.cfg.enable_temporal:
            if "vision" in z_pair_map:
                z_pred_vn = self.predict(z_map["vision"], "vision", "vision", action=batch["action"])
                tgt_vn = z_pair_map["vision"].detach() if self.cfg.detach_pred_target else z_pair_map["vision"]
                intra_losses.append(F.mse_loss(z_pred_vn, tgt_vn))
            if "sensor" in z_pair_map:
                z_pred_an = self.predict(z_map["sensor"], "sensor", "sensor", action=batch["action"])
                tgt_an = z_pair_map["sensor"].detach() if self.cfg.detach_pred_target else z_pair_map["sensor"]
                intra_losses.append(F.mse_loss(z_pred_an, tgt_an))
            if "text" in z_pair_map:
                z_pred_t2 = self.predict(z_map["text"], "text", "text", action=None)
                tgt_t2 = z_pair_map["text"].detach() if self.cfg.detach_pred_target else z_pair_map["text"]
                z_pred_t1 = self.predict(z_pair_map["text"], "text", "text", action=None)
                tgt_t1 = z_map["text"].detach() if self.cfg.detach_pred_target else z_map["text"]
                intra_losses.append(0.5 * (F.mse_loss(z_pred_t2, tgt_t2) + F.mse_loss(z_pred_t1, tgt_t1)))

        # Sum intra-modal losses across active modalities so each modality keeps
        # full intra-modal signal strength (matching single-modality baselines).
        world_loss = torch.stack(intra_losses).sum() if intra_losses else zero

        # 3. Cross-Modal Mutual-Learning JEPA Predictions: Z_m -> Z_n (all pairs m != n)
        xmodal_losses = []
        pair_metrics: dict[str, float] = {}
        if self.cfg.enable_cross_modal and len(self.active_modalities) >= 2:
            for src in self.active_modalities:
                for dst in self.active_modalities:
                    if src == dst:
                        continue
                    z_pred = self.predict(z_map[src], src, dst)
                    z_tgt = z_map[dst].detach() if self.cfg.detach_pred_target else z_map[dst]
                    pair_mse = F.mse_loss(z_pred, z_tgt)
                    xmodal_losses.append(pair_mse)
                    pair_metrics[f"mse_{src[0]}2{dst[0]}"] = float(pair_mse.detach().item())
            xmodal_loss = torch.stack(xmodal_losses).mean()
        else:
            xmodal_loss = zero

        # 4. Demand Regularizer (SIGReg/VICReg) + SADL Supply Regularizer per modality
        reg_total = zero
        reg_logs: dict[str, float] = {}
        for mod in self.active_modalities:
            h_reg = h_reg_map[mod]
            z_reg = z_reg_map[mod]
            if self.cfg.enable_demand_reg:
                out = self.regularizers[mod](h_reg, z_reg, enable_sadl=self.cfg.enable_sadl)
                reg_total = reg_total + out["loss"]
            else:
                with torch.no_grad():
                    out = self.regularizers[mod](h_reg.detach(), z_reg.detach(), enable_sadl=False)
            reg_logs[f"{mod}_demand_loss"] = float(out["demand_loss"].item())
            reg_logs[f"{mod}_supply_loss"] = float(out["supply_loss"].item())
            reg_logs[f"{mod}_q_demand"] = float(out["q_demand"].item())
            reg_logs[f"{mod}_k_supply"] = float(out["k_supply"].item())
            reg_logs[f"{mod}_k_exc"] = float(out["k_exc"].item())
            reg_logs[f"{mod}_k_tr"] = float(out["k_tr"].item())
            reg_logs[f"{mod}_h_centered_frac"] = float(out["h_centered_energy_frac"].item())
            reg_logs[f"{mod}_z_centered_frac"] = float(out["z_centered_energy_frac"].item())
            reg_logs[f"{mod}_sadl_active"] = float(out["sadl_active"].item())

        total_loss = (
            self.cfg.world_loss_weight * world_loss
            + self.cfg.cross_modal_weight * xmodal_loss
            + reg_total
        )

        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "world_loss": float(world_loss.detach().item()),
            "xmodal_loss": float(xmodal_loss.detach().item()),
            "reg_loss": float(reg_total.detach().item()),
            **pair_metrics,
            **reg_logs,
        }
        return total_loss, metrics
