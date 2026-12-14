"""Representation geometry diagnostics, linear probing, and cross-modal retrieval metrics."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from mm_jepa.regularizers import canonical_capacity_fraction, relative_excitation_capacity


def compute_effective_rank(features: torch.Tensor, eps: float = 1e-12) -> float:
    """Effective rank exp(H(sigma)) of centered representation matrix (RankMe / SADL metric)."""
    x = features.detach().float().cpu()
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    x = x - x.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(x)
    s = s[s > eps]
    if s.numel() == 0:
        return 1.0
    p = s / s.sum()
    entropy = -(p * torch.log(p + eps)).sum().item()
    return float(math.exp(entropy))


def compute_mean_pairwise_cosine(features: torch.Tensor, max_samples: int = 512) -> float:
    """Mean off-diagonal cosine similarity; approaches 1.0 under representation collapse."""
    x = features.detach().float().cpu()
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    x = x[:max_samples]
    normed = F.normalize(x, dim=-1, eps=1e-8)
    sim = normed @ normed.T
    n = sim.size(0)
    mask = ~torch.eye(n, dtype=torch.bool)
    return float(sim[mask].mean().item())


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    """Collect raw encoder H, projected Z, predictions, and ground-truth labels."""
    model.eval()
    h_buf: dict[str, list[torch.Tensor]] = {m: [] for m in model.active_modalities}
    z_buf: dict[str, list[torch.Tensor]] = {m: [] for m in model.active_modalities}
    z_next_buf: list[torch.Tensor] = []
    z_pred_next_buf: list[torch.Tensor] = []
    pred_buf: dict[tuple[str, str], list[torch.Tensor]] = {}
    label_buf: dict[str, list[torch.Tensor]] = {
        k: [] for k in ("shape1", "color1", "rel_lr", "motion", "quadrant", "state")
    }

    for batch in loader:
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        z_curr = {}
        for mod in model.active_modalities:
            h, z = model.encode(mod, batch_dev[mod])
            h_buf[mod].append(h.cpu())
            z_buf[mod].append(z.cpu())
            z_curr[mod] = z

        if "vision" in model.active_modalities:
            _, z_vn = model.encode("vision", batch_dev["vision_next"])
            z_pred_vn = model.predict(z_curr["vision"], "vision", "vision", action=batch_dev["action"])
            z_next_buf.append(z_vn.cpu())
            z_pred_next_buf.append(z_pred_vn.cpu())

        for src in model.active_modalities:
            for dst in model.active_modalities:
                if src == dst:
                    continue
                pred_buf.setdefault((src, dst), []).append(
                    model.predict(z_curr[src], src, dst).cpu()
                )

        for k in label_buf:
            label_buf[k].append(batch[k].cpu())

    out: dict[str, Any] = {
        "H": {m: torch.cat(v, dim=0) for m, v in h_buf.items()},
        "Z": {m: torch.cat(v, dim=0) for m, v in z_buf.items()},
        "preds": {pair: torch.cat(v, dim=0) for pair, v in pred_buf.items()},
        "labels": {k: torch.cat(v, dim=0) for k, v in label_buf.items()},
    }
    if z_next_buf:
        out["Z_vision_next"] = torch.cat(z_next_buf, dim=0)
        out["Z_pred_next"] = torch.cat(z_pred_next_buf, dim=0)
    return out


def evaluate_representation_geometry(
    val_feats: dict[str, Any],
    *,
    snr: float = 9.0,
    ridge: float = 1e-3,
) -> dict[str, dict[str, float]]:
    """Measure collapse vs health for every modality's encoder H and projector Z."""
    results: dict[str, dict[str, float]] = {}
    for mod in val_feats["H"]:
        h = val_feats["H"][mod]
        z = val_feats["Z"][mod]
        k_exc, h_centered = relative_excitation_capacity(h, snr=snr)
        q_exc, z_centered = relative_excitation_capacity(z, snr=snr)
        k_tr, cca_power = canonical_capacity_fraction(h, z, ridge=ridge, snr=snr)
        results[mod] = {
            "eff_rank_h": compute_effective_rank(h),
            "eff_rank_z": compute_effective_rank(z),
            "centered_frac_h": float(h_centered.item()),
            "centered_frac_z": float(z_centered.item()),
            "k_exc": float(k_exc.item()),
            "k_tr": float(k_tr.item()),
            "k_supply": float(min(k_exc.item(), k_tr.item())),
            "q_exc": float(q_exc.item()),
            "cca_mean_power": float(cca_power.item()),
            "avg_cos_h": compute_mean_pairwise_cosine(h),
            "avg_cos_z": compute_mean_pairwise_cosine(z),
        }
    return results


def _fit_classification_probe(
    x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray
) -> float:
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    # Detect degenerate / constant features safely
    if np.allclose(x_tr_s, 0.0) or np.isnan(x_tr_s).any():
        vals, counts = np.unique(y_tr, return_counts=True)
        maj = vals[np.argmax(counts)]
        return float((y_va == maj).mean())
    clf = LogisticRegression(max_iter=1000, C=0.5)
    clf.fit(x_tr_s, y_tr)
    return float(accuracy_score(y_va, clf.predict(x_va_s)))


def _fit_regression_probe(
    x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray
) -> float:
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_va_s = scaler.transform(x_va)
    if np.allclose(x_tr_s, 0.0) or np.isnan(x_tr_s).any():
        return 0.0
    reg = Ridge(alpha=10.0)
    reg.fit(x_tr_s, y_tr)
    return float(r2_score(y_va, reg.predict(x_va_s)))


def evaluate_linear_probes(
    train_feats: dict[str, Any],
    val_feats: dict[str, Any],
    *,
    site: str = "H",
) -> dict[str, dict[str, float]]:
    """Train frozen linear probes on raw encoder H (or projected Z) across semantic & physical tasks."""
    results: dict[str, dict[str, float]] = {}
    y_tr_all = {k: v.numpy() for k, v in train_feats["labels"].items()}
    y_va_all = {k: v.numpy() for k, v in val_feats["labels"].items()}

    for mod in train_feats[site]:
        x_tr = train_feats[site][mod].numpy()
        x_va = val_feats[site][mod].numpy()
        tasks: dict[str, float] = {}
        for task in ("shape1", "color1", "rel_lr", "quadrant", "motion"):
            tasks[task] = _fit_classification_probe(x_tr, y_tr_all[task], x_va, y_va_all[task])
        # Continuous physical position R^2 of object 1
        tasks["pos1_r2"] = _fit_regression_probe(
            x_tr, y_tr_all["state"][:, :2], x_va, y_va_all["state"][:, :2]
        )
        tasks["vel1_r2"] = _fit_regression_probe(
            x_tr, y_tr_all["state"][:, 2:4], x_va, y_va_all["state"][:, 2:4]
        )
        tasks["mean_cls_acc"] = float(
            np.mean([tasks["shape1"], tasks["color1"], tasks["rel_lr"], tasks["quadrant"], tasks["motion"]])
        )
        results[mod] = tasks
    return results


def _retrieval_from_embeddings(
    query: torch.Tensor, target: torch.Tensor, max_gallery: int = 512
) -> dict[str, float]:
    """Compute top-1, top-5, top-10 retrieval recall and normalized L2 prediction error."""
    q = query[:max_gallery].float()
    t = target[:max_gallery].float()
    n = q.size(0)
    # Cosine retrieval in predicted target space
    qn = F.normalize(q, dim=-1, eps=1e-8)
    tn = F.normalize(t, dim=-1, eps=1e-8)
    sim = qn @ tn.T  # [N, N]
    ranks = (sim.argsort(dim=1, descending=True) == torch.arange(n).unsqueeze(1)).nonzero()[:, 1]
    ranks_f = ranks.float()
    # Normalized prediction R^2 in latent space
    var_t = t.var(dim=0, unbiased=False).sum().clamp_min(1e-8)
    mse_norm = ((q - t).square().sum(dim=1).mean() / var_t).item()
    return {
        "r@1": float((ranks < 1).float().mean().item()),
        "r@5": float((ranks < 5).float().mean().item()),
        "r@10": float((ranks < 10).float().mean().item()),
        "median_rank": float(ranks_f.median().item() + 1.0),
        "latent_r2": float(1.0 - mse_norm),
    }


def evaluate_cross_modal_retrieval(val_feats: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Evaluate JEPA predictor retrieval across all modality pairs and temporal transitions."""
    results: dict[str, dict[str, float]] = {}
    for (src, dst), z_pred in val_feats["preds"].items():
        results[f"{src}->{dst}"] = _retrieval_from_embeddings(z_pred, val_feats["Z"][dst])
    if "Z_pred_next" in val_feats and "Z_vision_next" in val_feats:
        results["vision_t+a->vision_t+1"] = _retrieval_from_embeddings(
            val_feats["Z_pred_next"], val_feats["Z_vision_next"]
        )
    return results
