"""Multimodal Mutual-Learning JEPA with Supply And Demand Loss (SADL)."""

from mm_jepa.data import MultimodalSceneDataset, SceneWorldConfig, build_dataloaders
from mm_jepa.metrics import (
    compute_effective_rank,
    evaluate_cross_modal_retrieval,
    evaluate_linear_probes,
    evaluate_representation_geometry,
)
from mm_jepa.model import MultimodalJEPA, MultimodalJEPAConfig
from mm_jepa.regularizers import (
    SADLRegularizer,
    SIGReg,
    VICRegDemand,
    canonical_capacity_fraction,
    relative_excitation_capacity,
)

__all__ = [
    "MultimodalJEPA",
    "MultimodalJEPAConfig",
    "MultimodalSceneDataset",
    "SceneWorldConfig",
    "build_dataloaders",
    "SADLRegularizer",
    "SIGReg",
    "VICRegDemand",
    "canonical_capacity_fraction",
    "relative_excitation_capacity",
    "compute_effective_rank",
    "evaluate_linear_probes",
    "evaluate_cross_modal_retrieval",
    "evaluate_representation_geometry",
]
