import torch
from torch import nn
from torch_scatter import scatter_sum

from .prototype import ProtoSubgraph
from .relative import get_relative_diff


def diffuse_scores(center_scores, neighbor_scores, pair_center_pos, pair_scores, beta=0.5):
    if pair_center_pos.numel() == 0:
        return center_scores
    aggregated = scatter_sum(
        neighbor_scores * pair_scores.unsqueeze(-1),
        pair_center_pos,
        dim=0,
        dim_size=center_scores.size(0),
    )
    weights = scatter_sum(
        pair_scores,
        pair_center_pos,
        dim=0,
        dim_size=center_scores.size(0),
    ).clamp_min(1e-8)
    return beta * center_scores + (1.0 - beta) * aggregated / weights.unsqueeze(-1)


def classwise_quantile(scores, labels, alpha, previous_qhat=None):
    num_classes = scores.size(1)
    if previous_qhat is None:
        qhat = scores.new_ones(num_classes)
    else:
        qhat = previous_qhat.to(device=scores.device, dtype=scores.dtype).clone()
    for class_idx in range(num_classes):
        class_mask = labels == class_idx
        if class_mask.any():
            class_scores = scores[class_mask]
            class_labels = labels[class_mask]
            true_scores = class_scores[
                torch.arange(class_labels.numel(), device=scores.device),
                class_labels,
            ]
            level = min((true_scores.numel() + 1) * (1 - alpha) / true_scores.numel(), 1.0)
            qhat[class_idx] = torch.quantile(true_scores, level, interpolation="higher")
    return qhat


def prediction_sets(scores, qhat):
    return scores <= qhat.to(device=scores.device, dtype=scores.dtype).view(1, -1)


class ConformalPrediction(nn.Module):
    def __init__(
        self,
        num_prototypes,
        hidden_dim,
        relative_diff_dim,
        num_classes,
        alpha=0.05,
        beta=0.5,
    ):
        super().__init__()
        self.proto_subgraph = ProtoSubgraph(num_prototypes, hidden_dim)
        self.relative_diff = nn.Sequential(
            nn.Linear(relative_diff_dim, num_classes),
            nn.Sigmoid(),
        )
        self.mix_weight = nn.Parameter(torch.ones(1))
        self.alpha = alpha
        self.beta = beta
        self.register_buffer("qhat_prev", torch.ones(num_classes))

    def compute_intermediate_scores(self, edge_subgraphs):
        subgraph_embed, proto_loss, pair_scores = self.proto_subgraph(edge_subgraphs)
        relative_features = get_relative_diff(edge_subgraphs, pair_scores)
        center_scores = 1.0 - edge_subgraphs.center_edge_probs
        center_scores = center_scores + self.mix_weight * self.relative_diff(relative_features)
        return center_scores, proto_loss, pair_scores

    def compute_scores(self, edge_subgraphs, neighbor_intermediate_scores=None):
        center_scores, proto_loss, pair_scores = self.compute_intermediate_scores(edge_subgraphs)
        if edge_subgraphs.pair_neighbor_local.numel() == 0:
            return center_scores, proto_loss, pair_scores
        if neighbor_intermediate_scores is None:
            raise ValueError("neighbor_intermediate_scores is required for temporal diffusion")
        neighbor_intermediate_scores = neighbor_intermediate_scores.to(center_scores.device)
        if neighbor_intermediate_scores.size(0) == edge_subgraphs.num_unique_edges:
            neighbor_scores = neighbor_intermediate_scores[edge_subgraphs.pair_neighbor_local]
        elif neighbor_intermediate_scores.size(0) == edge_subgraphs.pair_neighbor_local.numel():
            neighbor_scores = neighbor_intermediate_scores
        else:
            raise ValueError("neighbor_intermediate_scores has incompatible shape")
        scores = diffuse_scores(
            center_scores,
            neighbor_scores,
            edge_subgraphs.pair_center_pos,
            pair_scores,
            beta=self.beta,
        )
        return scores, proto_loss, pair_scores

    def get_qhat(self, scores, labels):
        qhat = classwise_quantile(scores, labels, self.alpha, self.qhat_prev)
        if self.training:
            self.qhat_prev.copy_(qhat.detach())
        return qhat

    def forward(self, edge_subgraphs, neighbor_intermediate_scores=None):
        return self.compute_scores(
            edge_subgraphs,
            neighbor_intermediate_scores,
        )
