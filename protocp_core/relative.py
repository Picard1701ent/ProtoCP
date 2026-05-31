import torch
from torch_scatter import scatter_sum


def get_motif_relative_diff(edge_subgraphs, pair_scores):
    center_local_ids = edge_subgraphs.center_local_ids
    num_centers = center_local_ids.size(0)
    two_hop_raw = edge_subgraphs.two_hop_count
    triangle_raw = edge_subgraphs.triangle_count
    if two_hop_raw is None or triangle_raw is None:
        return torch.zeros(num_centers, 4, device=edge_subgraphs.device)
    pair_neighbor_local = edge_subgraphs.pair_neighbor_local
    pair_center_pos = edge_subgraphs.pair_center_pos
    if pair_neighbor_local.numel() == 0:
        return torch.zeros(num_centers, 4, device=edge_subgraphs.device)
    pair_center_local = center_local_ids[pair_center_pos]
    two_hop = torch.log1p(two_hop_raw.float())
    triangle = torch.log1p(triangle_raw.float())
    weights = pair_scores
    weight_sum = scatter_sum(weights, pair_center_pos, dim=0, dim_size=num_centers).clamp_min(1e-8)
    center_two_hop = two_hop[pair_center_local]
    neighbor_two_hop = two_hop[pair_neighbor_local]
    center_triangle = triangle[pair_center_local]
    neighbor_triangle = triangle[pair_neighbor_local]
    two_hop_mean = scatter_sum(
        neighbor_two_hop * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum
    two_hop_diff = scatter_sum(
        torch.abs(center_two_hop - neighbor_two_hop) * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum
    triangle_mean = scatter_sum(
        neighbor_triangle * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum
    triangle_diff = scatter_sum(
        torch.abs(center_triangle - neighbor_triangle) * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum
    return torch.stack([two_hop_mean, two_hop_diff, triangle_mean, triangle_diff], dim=1)


def get_relative_diff(edge_subgraphs, pair_scores):
    edge_probs_all = edge_subgraphs.edge_probs_all
    pair_neighbor_local = edge_subgraphs.pair_neighbor_local
    pair_center_pos = edge_subgraphs.pair_center_pos
    center_local_ids = edge_subgraphs.center_local_ids
    num_centers = center_local_ids.size(0)
    prob_dim = edge_probs_all.size(-1)
    degree_sum = edge_subgraphs.degree_sum
    degree_diff = edge_subgraphs.degree_diff
    degree_product = edge_subgraphs.degree_product
    has_graph_features = (
        degree_sum is not None
        and degree_diff is not None
        and degree_product is not None
    )
    if pair_neighbor_local.numel() == 0:
        feature_dim = 3 * prob_dim + (10 if has_graph_features else 0)
        return torch.zeros(num_centers, feature_dim, device=edge_probs_all.device)
    pair_center_local = center_local_ids[pair_center_pos]
    weights = pair_scores.unsqueeze(-1)
    weight_sum = scatter_sum(pair_scores, pair_center_pos, dim=0, dim_size=num_centers).clamp_min(1e-8)
    center_probs = edge_probs_all[pair_center_local]
    neighbor_probs = edge_probs_all[pair_neighbor_local]
    mean_prob_diff = scatter_sum(
        torch.abs(center_probs - neighbor_probs) * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum.unsqueeze(-1)
    neighbor_prob_mean = scatter_sum(
        neighbor_probs * weights,
        pair_center_pos,
        dim=0,
        dim_size=num_centers,
    ) / weight_sum.unsqueeze(-1)
    features = [
        neighbor_prob_mean,
        mean_prob_diff,
        edge_subgraphs.center_edge_probs - neighbor_prob_mean,
    ]
    if has_graph_features:
        center_degree_sum = degree_sum[pair_center_local]
        neighbor_degree_sum = degree_sum[pair_neighbor_local]
        neighbor_degree_diff = degree_diff[pair_neighbor_local]
        center_degree_product = degree_product[pair_center_local]
        neighbor_degree_product = degree_product[pair_neighbor_local]
        neighbor_degree_sum_mean = scatter_sum(
            neighbor_degree_sum * pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=num_centers,
        ) / weight_sum
        neighbor_degree_diff_mean = scatter_sum(
            neighbor_degree_diff * pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=num_centers,
        ) / weight_sum
        neighbor_degree_product_mean = scatter_sum(
            neighbor_degree_product * pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=num_centers,
        ) / weight_sum
        mean_degree_sum_diff = scatter_sum(
            torch.abs(center_degree_sum - neighbor_degree_sum) * pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=num_centers,
        ) / weight_sum
        mean_degree_product_diff = scatter_sum(
            torch.abs(center_degree_product - neighbor_degree_product) * pair_scores,
            pair_center_pos,
            dim=0,
            dim_size=num_centers,
        ) / weight_sum

        def normalize(values):
            values = values.float()
            return (values - values.mean()) / values.std(unbiased=False).clamp_min(1e-6)

        features.extend(
            [
                normalize(degree_diff[center_local_ids]).unsqueeze(-1),
                normalize(neighbor_degree_diff_mean).unsqueeze(-1),
                normalize(neighbor_degree_sum_mean).unsqueeze(-1),
                normalize(neighbor_degree_product_mean).unsqueeze(-1),
                normalize(mean_degree_sum_diff).unsqueeze(-1),
                normalize(mean_degree_product_diff).unsqueeze(-1),
                get_motif_relative_diff(edge_subgraphs, pair_scores),
            ]
        )
    return torch.cat(features, dim=-1)
