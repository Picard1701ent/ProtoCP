import torch
from torch import nn
from torch_scatter import scatter_softmax
from torch_scatter import scatter_sum


class ProtoSubgraph(nn.Module):
    def __init__(self, num_prototypes, hidden_dim, margin=1.0):
        super().__init__()
        self.margin = margin
        self.pos_prototypes = nn.Parameter(torch.empty(num_prototypes, hidden_dim))
        self.neg_prototypes = nn.Parameter(torch.empty(num_prototypes, hidden_dim))
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.pos_prototypes)
        nn.init.xavier_uniform_(self.neg_prototypes)
        for layer in self.score_head:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def compute_pair_scores(
        self,
        edge_x,
        pair_neighbor_local,
        pair_center_pos,
        center_local_ids,
    ):
        if pair_neighbor_local.numel() == 0:
            return edge_x.new_empty((0,))
        pair_center_local = center_local_ids[pair_center_pos]
        neighbor_x = edge_x[pair_neighbor_local]
        center_x = edge_x[pair_center_local]
        logits = self.score_head(torch.cat([neighbor_x, center_x], dim=-1)).squeeze(-1)
        return scatter_softmax(logits, pair_center_pos, dim=0)

    def extract_subgraph_embedding(
        self,
        edge_x,
        pair_neighbor_local,
        pair_center_pos,
        pair_scores,
        center_local_ids,
    ):
        center_x = edge_x[center_local_ids]
        if pair_neighbor_local.numel() == 0:
            return center_x.clone()
        weighted_messages = edge_x[pair_neighbor_local] * pair_scores.unsqueeze(-1)
        aggregated = scatter_sum(
            weighted_messages,
            pair_center_pos,
            dim=0,
            dim_size=center_local_ids.size(0),
        )
        weights = scatter_sum(
            pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=center_local_ids.size(0),
        )
        return center_x + aggregated / weights.clamp_min(1e-8).unsqueeze(-1)

    def cal_proto_loss(self, subgraph_embed, edge_labels):
        valid_mask = edge_labels != 2
        if not valid_mask.any():
            return subgraph_embed.new_tensor(0.0)
        subgraph_embed = subgraph_embed[valid_mask]
        edge_labels = edge_labels[valid_mask]
        sub_norm = subgraph_embed / subgraph_embed.norm(dim=1, keepdim=True).clamp_min(1e-8)
        pos_norm = self.pos_prototypes / self.pos_prototypes.norm(dim=1, keepdim=True).clamp_min(1e-8)
        neg_norm = self.neg_prototypes / self.neg_prototypes.norm(dim=1, keepdim=True).clamp_min(1e-8)
        pos_dist = 1.0 - torch.matmul(sub_norm, pos_norm.t())
        neg_dist = 1.0 - torch.matmul(sub_norm, neg_norm.t())
        min_pos_dist = pos_dist.min(dim=1).values
        min_neg_dist = neg_dist.min(dim=1).values
        pos_mask = (edge_labels == 1).float()
        neg_mask = (edge_labels == 0).float()
        pos_loss = pos_mask * (min_pos_dist + torch.relu(self.margin - min_neg_dist))
        neg_loss = neg_mask * (min_neg_dist + torch.relu(self.margin - min_pos_dist))
        return (pos_loss + neg_loss).mean()

    def forward(self, edge_subgraphs):
        pair_scores = self.compute_pair_scores(
            edge_subgraphs.edge_x,
            edge_subgraphs.pair_neighbor_local,
            edge_subgraphs.pair_center_pos,
            edge_subgraphs.center_local_ids,
        )
        subgraph_embed = self.extract_subgraph_embedding(
            edge_subgraphs.edge_x,
            edge_subgraphs.pair_neighbor_local,
            edge_subgraphs.pair_center_pos,
            pair_scores,
            edge_subgraphs.center_local_ids,
        )
        proto_loss = self.cal_proto_loss(subgraph_embed, edge_subgraphs.center_edge_labels)
        return subgraph_embed, proto_loss, pair_scores
