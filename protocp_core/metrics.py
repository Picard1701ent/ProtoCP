import torch

from .conformal import prediction_sets


def evaluate_prediction_sets(scores, labels, qhat, ignore_label=2):
    mask = labels != ignore_label
    scores = scores[mask]
    labels = labels[mask]
    if labels.numel() == 0:
        return {
            "coverage": 0.0,
            "efficiency": 0.0,
            "set_sizes": scores.new_empty((0,)),
            "prediction_sets": scores.new_empty(scores.shape, dtype=torch.bool),
        }
    sets = prediction_sets(scores, qhat)
    set_sizes = sets.sum(dim=1).float()
    empty_mask = set_sizes == 0
    if empty_mask.any():
        set_sizes = torch.where(
            empty_mask,
            torch.full_like(set_sizes, scores.size(1), dtype=torch.float32),
            set_sizes,
        )
    covered = sets[torch.arange(labels.numel(), device=scores.device), labels]
    return {
        "coverage": covered.float().mean().item(),
        "efficiency": set_sizes.mean().item(),
        "set_sizes": set_sizes,
        "prediction_sets": sets,
    }
