from types import SimpleNamespace

import torch


GRAPH_FEATURE_KEYS = (
    "graph_src_degree",
    "graph_dst_degree",
    "graph_src_out_degree",
    "graph_src_in_degree",
    "graph_dst_out_degree",
    "graph_dst_in_degree",
    "graph_degree_sum",
    "graph_degree_diff",
    "graph_degree_min",
    "graph_degree_max",
    "graph_degree_product",
    "graph_two_hop_count",
    "graph_triangle_count",
)


class TemporalSubgraphSampler:
    def __init__(self, k_hop, num_neighbors):
        self.k_hop = k_hop
        self.num_neighbors = list(num_neighbors)[:k_hop]

    def sample_subgraph_for_edges(self, temporal_data, center_edge_ids):
        src = temporal_data.src
        dst = temporal_data.dst
        edge_order = temporal_data.edge_order
        num_nodes = int(torch.stack([src.max(), dst.max()]).max().item()) + 1
        adjacency = self._build_temporal_adjacency(src, dst, edge_order, num_nodes)
        subgraphs = []
        for center_id in center_edge_ids.tolist():
            center_order = edge_order[center_id].item()
            sampled_edges = {center_id}
            current_nodes = {src[center_id].item(), dst[center_id].item()}
            for k_neighbors in self.num_neighbors:
                next_nodes = set()
                for node in current_nodes:
                    valid_neighbors = [
                        (neighbor, edge_id, neighbor_order)
                        for neighbor, edge_id, neighbor_order in adjacency[node]
                        if neighbor_order < center_order and edge_id not in sampled_edges
                    ]
                    valid_neighbors.sort(key=lambda item: item[2], reverse=True)
                    for neighbor, edge_id, neighbor_order in valid_neighbors[:k_neighbors]:
                        sampled_edges.add(edge_id)
                        next_nodes.add(neighbor)
                current_nodes = next_nodes
                if not current_nodes:
                    break
            pair_i = []
            pair_j = []
            for neighbor_id in sampled_edges:
                if neighbor_id != center_id:
                    pair_i.append(neighbor_id)
                    pair_j.append(center_id)
            subgraphs.append(
                {
                    "edges": list(sampled_edges),
                    "center": center_id,
                    "pair_i": pair_i,
                    "pair_j": pair_j,
                }
            )
        return subgraphs

    def _build_temporal_adjacency(self, src, dst, edge_order, num_nodes):
        adjacency = [[] for _ in range(num_nodes)]
        for edge_id in range(src.numel()):
            source = src[edge_id].item()
            target = dst[edge_id].item()
            order = edge_order[edge_id].item()
            adjacency[source].append((target, edge_id, order))
            adjacency[target].append((source, edge_id, order))
        return adjacency


class SubgraphBatch:
    def __init__(
        self,
        subgraph_data_list,
        temporal_data,
        batch_size,
        edge_probs,
        edge_labels,
        edge_graph_features=None,
    ):
        self.subgraph_data_list = subgraph_data_list
        self.temporal_data = temporal_data
        self.edge_probs_full = edge_probs
        self.edge_labels_full = edge_labels
        self.edge_graph_features = edge_graph_features or {}
        self.batched_subgraphs = []
        for batch_start in range(0, len(subgraph_data_list), batch_size):
            batch_end = min(batch_start + batch_size, len(subgraph_data_list))
            center_edge_ids = []
            pair_i_global = []
            pair_j_global = []
            for subgraph_id in range(batch_start, batch_end):
                subgraph = subgraph_data_list[subgraph_id]
                center_id = subgraph["center"]
                center_edge_ids.append(center_id)
                pair_i_global.extend(subgraph["pair_i"])
                pair_j_global.extend(subgraph["pair_j"])
            involved_edges = sorted(set(center_edge_ids) | set(pair_i_global))
            global_to_local = {edge_id: local_id for local_id, edge_id in enumerate(involved_edges)}
            center_global_to_pos = {edge_id: pos for pos, edge_id in enumerate(center_edge_ids)}
            unique_edge_ids = torch.tensor(involved_edges, dtype=torch.long)
            center_global_ids = torch.tensor(center_edge_ids, dtype=torch.long)
            center_local_ids = torch.tensor(
                [global_to_local[edge_id] for edge_id in center_edge_ids],
                dtype=torch.long,
            )
            pair_neighbor_local = torch.tensor(
                [global_to_local[edge_id] for edge_id in pair_i_global],
                dtype=torch.long,
            )
            pair_center_pos = torch.tensor(
                [center_global_to_pos[edge_id] for edge_id in pair_j_global],
                dtype=torch.long,
            )
            batch_data = {
                "num_unique_edges": len(involved_edges),
                "num_centers": len(center_edge_ids),
                "unique_edge_ids": unique_edge_ids,
                "center_local_ids": center_local_ids,
                "center_global_ids": center_global_ids,
                "edge_x": temporal_data.msg[unique_edge_ids],
                "edge_probs_all": edge_probs[unique_edge_ids],
                "edge_labels_all": edge_labels[unique_edge_ids],
                "pair_neighbor_local": pair_neighbor_local,
                "pair_center_pos": pair_center_pos,
            }
            for key, value in self.edge_graph_features.items():
                batch_data[f"graph_{key.removeprefix('graph_')}"] = value[unique_edge_ids]
            self.batched_subgraphs.append(batch_data)

    def __len__(self):
        return len(self.batched_subgraphs)

    def __getitem__(self, index):
        return SubgraphBatchItem(self.batched_subgraphs[index])

    def __iter__(self):
        for batch_data in self.batched_subgraphs:
            yield SubgraphBatchItem(batch_data)


class SubgraphBatchItem:
    def __init__(self, batch_data):
        self._batch_data = batch_data
        self._device = None
        self._cache = {}
        self.num_unique_edges = batch_data["num_unique_edges"]
        self.num_centers = batch_data["num_centers"]

    def to(self, device):
        if self._device != device:
            self._device = device
            self._cache = {}
        return self

    def _get_tensor(self, key):
        if key not in self._cache:
            tensor = self._batch_data.get(key)
            if tensor is not None and self._device is not None:
                tensor = tensor.to(self._device)
            self._cache[key] = tensor
        return self._cache[key]

    @property
    def device(self):
        return self._device or torch.device("cpu")

    @property
    def edge_x(self):
        return self._get_tensor("edge_x")

    @property
    def edge_probs_all(self):
        return self._get_tensor("edge_probs_all")

    @property
    def edge_labels_all(self):
        return self._get_tensor("edge_labels_all")

    @property
    def pair_neighbor_local(self):
        return self._get_tensor("pair_neighbor_local")

    @property
    def pair_center_pos(self):
        return self._get_tensor("pair_center_pos")

    @property
    def center_local_ids(self):
        return self._get_tensor("center_local_ids")

    @property
    def center_global_ids(self):
        return self._get_tensor("center_global_ids")

    @property
    def unique_edge_ids(self):
        return self._get_tensor("unique_edge_ids")

    @property
    def center_edge_probs(self):
        return self.edge_probs_all[self.center_local_ids]

    @property
    def center_edge_labels(self):
        return self.edge_labels_all[self.center_local_ids]

    @property
    def src_degree(self):
        return self._get_tensor("graph_src_degree")

    @property
    def dst_degree(self):
        return self._get_tensor("graph_dst_degree")

    @property
    def src_out_degree(self):
        return self._get_tensor("graph_src_out_degree")

    @property
    def src_in_degree(self):
        return self._get_tensor("graph_src_in_degree")

    @property
    def dst_out_degree(self):
        return self._get_tensor("graph_dst_out_degree")

    @property
    def dst_in_degree(self):
        return self._get_tensor("graph_dst_in_degree")

    @property
    def degree_sum(self):
        return self._get_tensor("graph_degree_sum")

    @property
    def degree_diff(self):
        return self._get_tensor("graph_degree_diff")

    @property
    def degree_product(self):
        return self._get_tensor("graph_degree_product")

    @property
    def two_hop_count(self):
        return self._get_tensor("graph_two_hop_count")

    @property
    def triangle_count(self):
        return self._get_tensor("graph_triangle_count")


class EdgeSubgraph:
    def __init__(self, k_hop, num_neighbors, batch_size, graph_feature_keys=GRAPH_FEATURE_KEYS):
        self.k_hop = k_hop
        self.num_neighbors = num_neighbors
        self.batch_size = batch_size
        self.graph_feature_keys = graph_feature_keys
        self.temporal_sampler = TemporalSubgraphSampler(k_hop, num_neighbors)

    def __call__(
        self,
        temporal_data,
        edge_probs,
        edge_labels,
        center_edge_ids,
        edge_graph_features=None,
    ):
        if edge_graph_features is None:
            edge_graph_features = {}
            for key in self.graph_feature_keys:
                if hasattr(temporal_data, key):
                    edge_graph_features[key] = getattr(temporal_data, key).cpu()
        else:
            edge_graph_features = {
                key: value.cpu()
                for key, value in edge_graph_features.items()
            }
        temporal_data = SimpleNamespace(
            src=temporal_data.src.cpu(),
            dst=temporal_data.dst.cpu(),
            t=temporal_data.t.cpu(),
            msg=temporal_data.msg.cpu(),
            edge_order=temporal_data.edge_order.cpu(),
        )
        center_edge_ids = center_edge_ids.cpu().long()
        if center_edge_ids.numel() == 0:
            subgraphs = []
        else:
            subgraphs = self.temporal_sampler.sample_subgraph_for_edges(
                temporal_data,
                center_edge_ids,
            )
        return SubgraphBatch(
            subgraphs,
            temporal_data,
            self.batch_size,
            edge_probs.cpu(),
            edge_labels.cpu(),
            edge_graph_features,
        )
