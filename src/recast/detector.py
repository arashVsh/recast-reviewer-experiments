from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from .backbones import FeatureBackbone, freeze


@dataclass
class DetectorOutput:
    logit: torch.Tensor
    representation: torch.Tensor
    energy: torch.Tensor
    adjacency: torch.Tensor


class ProjectionHead(nn.Module):
    def __init__(self, channels: int, node_dim: int):
        super().__init__()
        self.linear = nn.Linear(channels, node_dim)
        self.norm = nn.LayerNorm(node_dim)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        pooled = functional.adaptive_avg_pool2d(feature, 1).flatten(1)
        return self.norm(functional.gelu(self.linear(pooled)))


class GraphLayer(nn.Module):
    def __init__(self, node_dim: int, dropout: float):
        super().__init__()
        self.self_linear = nn.Linear(node_dim, node_dim, bias=False)
        self.neighbor_linear = nn.Linear(node_dim, node_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        neighbors = torch.bmm(adjacency, nodes)
        updated = self.self_linear(nodes) + self.neighbor_linear(neighbors)
        return self.dropout(functional.gelu(updated))


class DynamicGraphHead(nn.Module):
    def __init__(self, node_dim: int, num_nodes: int, layers: int, dropout: float):
        super().__init__()
        self.num_nodes = num_nodes
        self.layers = nn.ModuleList(
            GraphLayer(node_dim, dropout) for _ in range(layers)
        )
        self.gate = nn.Linear(node_dim, 1)
        representation_dim = 2 * node_dim + num_nodes * num_nodes + 1
        self.readout = nn.Sequential(
            nn.Linear(representation_dim, node_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(node_dim, 1),
        )

    def forward(self, nodes: torch.Tensor) -> DetectorOutput:
        normalized = nodes / (torch.linalg.vector_norm(nodes, dim=-1, keepdim=True) + 1e-8)
        similarities = torch.relu(torch.bmm(normalized, normalized.transpose(1, 2)))
        identity = torch.eye(
            self.num_nodes, device=nodes.device, dtype=nodes.dtype
        ).unsqueeze(0)
        adjacency = similarities + identity
        adjacency = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        hidden = nodes
        for layer in self.layers:
            hidden = layer(hidden, adjacency)
        weights = torch.softmax(self.gate(hidden), dim=1)
        weighted = (weights * hidden).sum(dim=1)
        maximum = hidden.max(dim=1).values
        differences = hidden.unsqueeze(2) - hidden.unsqueeze(1)
        squared_distance = differences.square().sum(dim=-1)
        energy = (adjacency * squared_distance).sum(dim=(1, 2)) / self.num_nodes
        representation = torch.cat(
            [weighted, maximum, adjacency.flatten(1), energy.unsqueeze(1)], dim=1
        )
        logit = self.readout(representation).squeeze(1)
        return DetectorOutput(logit, representation, energy, adjacency)


class ConcatenationHead(nn.Module):
    """Graph-free control with comparable capacity and the same readout shape."""

    def __init__(self, node_dim, num_nodes, layers, dropout):
        super().__init__()
        representation_dim = 2 * node_dim + num_nodes**2 + 1
        flat_dim = num_nodes * node_dim
        graph_budget = 2 * layers * node_dim**2 + node_dim + 1
        width = max(1, round((graph_budget - representation_dim) /
                             (flat_dim + representation_dim + 1)))
        self.mlp = nn.Sequential(
            nn.Flatten(1), nn.Linear(flat_dim, width), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width, representation_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.readout = nn.Sequential(
            nn.Linear(representation_dim, node_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(node_dim, 1),
        )

    def forward(self, nodes):
        representation = self.mlp(nodes)
        return DetectorOutput(self.readout(representation).squeeze(1), representation,
                              nodes.new_zeros(len(nodes)), nodes.new_empty(len(nodes), 0, 0))


class SourceDetector(nn.Module):
    def __init__(
        self,
        backbone: FeatureBackbone,
        node_dim: int,
        graph_layers: int,
        dropout: float,
        graph_free: bool = False,
    ):
        super().__init__()
        self.backbone = freeze(backbone)
        self.node_dim = node_dim
        self.projections = nn.ModuleList(
            ProjectionHead(channels, node_dim) for channels in backbone.stage_channels
        )
        head = ConcatenationHead if graph_free else DynamicGraphHead
        self.graph = head(
            node_dim, len(backbone.stage_channels), graph_layers, dropout
        )

    def nodes(self, x: torch.Tensor) -> torch.Tensor:
        return self.project_features(self.backbone.forward_features(x))

    def project_features(self, features) -> torch.Tensor:
        return torch.stack(
            [
                projection(feature)
                for projection, feature in zip(self.projections, features)
            ],
            1,
        )

    def forward(self, x: torch.Tensor) -> DetectorOutput:
        return self.graph(self.nodes(x))


class Rectifier(nn.Module):
    def __init__(self, node_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(2 * node_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, node_dim),
        )

    def forward(self, target: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([target, reference], dim=-1))

    def zero_initialize_output(self) -> None:
        """Start residual adaptation at the identity mapping."""
        output = self.network[-1]
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)


class TransferDetector(nn.Module):
    def __init__(
        self,
        source_detector: SourceDetector,
        target_backbone: FeatureBackbone,
        target_channels: Sequence[int],
        node_dim: int,
        rectifier_hidden_dim: int,
        rectifier_scale: float,
        variant: str,
        zero_initialize_rectifiers: bool = False,
    ):
        super().__init__()
        self.source_detector = freeze(source_detector)
        self.target_backbone = freeze(target_backbone)
        self.variant = variant
        self.rectifier_scale = rectifier_scale
        self.fresh_head = None
        self.target_projections = nn.ModuleList(
            ProjectionHead(channels, node_dim) for channels in target_channels
        )
        head_rng = torch.random.get_rng_state() if variant == "distill" else None
        self.rectifiers = nn.ModuleList(
            Rectifier(node_dim, rectifier_hidden_dim) for _ in target_channels
        )
        if zero_initialize_rectifiers:
            for rectifier in self.rectifiers:
                rectifier.zero_initialize_output()
        self._initialize_target_projections()
        if variant in {"fresh_graph", "distill"}:
            source_graph = source_detector.graph
            with torch.random.fork_rng(devices=[]):
                if head_rng is not None:
                    torch.random.set_rng_state(head_rng)
                self.fresh_head = DynamicGraphHead(
                    node_dim, len(target_channels), len(source_graph.layers),
                    source_graph.layers[0].dropout.p,
                )

    @property
    def graph(self) -> nn.Module:
        return self.fresh_head if self.fresh_head is not None else self.source_detector.graph

    def _initialize_target_projections(self) -> None:
        # Copy compatible stages; others retain PyTorch's seeded initialization.
        if self.variant == "distill":
            return
        for source, target in zip(
            self.source_detector.projections, self.target_projections
        ):
            if source.linear.weight.shape == target.linear.weight.shape:
                target.load_state_dict(source.state_dict())

    def adaptable_parameters(self):
        yield from self.target_projections.parameters()
        if self.variant not in {"no_rectifier", "distill", "feature_align", "coral"}:
            yield from self.rectifiers.parameters()
        if self.fresh_head is not None:
            yield from self.fresh_head.parameters()

    def adaptable_state_dict(self) -> dict[str, dict]:
        state = {
            "target_projections": self.target_projections.state_dict(),
            "rectifiers": self.rectifiers.state_dict(),
        }
        if self.fresh_head is not None:
            state["fresh_head"] = self.fresh_head.state_dict()
        return state

    def load_adaptable_state_dict(self, state: dict[str, dict]) -> None:
        self.target_projections.load_state_dict(state["target_projections"])
        self.rectifiers.load_state_dict(state["rectifiers"])
        if self.fresh_head is not None:
            self.fresh_head.load_state_dict(state["fresh_head"])

    def target_nodes(self, x: torch.Tensor) -> torch.Tensor:
        return self.project_features(self.target_backbone.forward_features(x))

    def project_features(self, features) -> torch.Tensor:
        return torch.stack(
            [
                projection(feature)
                for projection, feature in zip(self.target_projections, features)
            ],
            1,
        )

    def forward(self, x: torch.Tensor) -> DetectorOutput:
        return self.from_target_nodes(x, self.target_nodes(x))

    def from_target_nodes(self, x, target_nodes) -> DetectorOutput:
        if self.variant in {"direct", "no_rectifier", "distill", "feature_align", "coral"}:
            corrected = target_nodes
        else:
            if self.variant == "no_source_reference":
                references = torch.zeros_like(target_nodes)
            else:
                if self.training:
                    with torch.no_grad():
                        references = self.source_detector.nodes(x)
                else:
                    # White-box evaluation differentiates the frozen input path.
                    references = self.source_detector.nodes(x)
            residuals = torch.stack(
                [
                    rectifier(target_nodes[:, index], references[:, index])
                    for index, rectifier in enumerate(self.rectifiers)
                ],
                dim=1,
            )
            corrected = target_nodes + self.rectifier_scale * torch.tanh(residuals)
        return self.graph(corrected)


def detector_trainable(module: nn.Module) -> None:
    module.train()
    if isinstance(module, TransferDetector):
        module.source_detector.eval()
        module.target_backbone.eval()
    elif isinstance(module, SourceDetector):
        module.backbone.eval()
    for child in module.modules():
        if isinstance(child, FeatureBackbone):
            child.eval()
