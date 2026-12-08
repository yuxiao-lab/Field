"""Prepare source data, reviewed clusters and parent-preserving training units."""
from importlib import import_module

_EXPORTS = {
    "filter_source": "qc",
    "TissueROIResult": "roi", "tissue_roi_mask": "roi", "select_tissue_roi": "roi",
    "spatial_component_mask": "spatial_cleanup", "clean_spatial_components": "spatial_cleanup",
    "run_icpc": "icpc",
    "VisionReviewConfig": "cluster_review", "prepare_cluster_review": "cluster_review",
    "review_cluster_pairs": "cluster_review", "apply_cluster_review": "cluster_review",
    "approve_cluster_review": "cluster_review", "review_cluster_batch": "cluster_review",
    "GridAugmentationResult": "grid_augmentation", "augment_grid_units": "grid_augmentation",
    "TrainingUnitResult": "training_units", "build_training_units": "training_units",
    "validate_training_units": "training_units",
    "apply_spatial_transform": "manifests", "validate_pair_manifest": "manifests",
    "inherit_unit_splits": "manifests", "audit_slice_split_overlap": "manifests",
    "prepare_flow_manifest": "flow_manifest",
}
__all__ = list(_EXPORTS)

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
