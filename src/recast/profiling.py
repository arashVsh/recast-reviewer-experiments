"""Measure clean end-to-end inference, sharing the target classifier's features."""
from __future__ import annotations

import statistics
import time
from contextlib import nullcontext

import torch

from .detector import TransferDetector


@torch.no_grad()
def profile_inference(detector, classifier, loader, device):
    detector.eval()
    classifier.eval()
    images = next(iter(loader))[0][:16].to(device)
    uses_cuda = device.startswith("cuda")
    sync = (lambda: torch.cuda.synchronize(device)) if uses_cuda else lambda: None
    transfer = isinstance(detector, TransferDetector)
    source_guided = transfer and detector.variant not in {
        "direct", "no_rectifier", "no_source_reference", "distill", "feature_align", "coral",
    }
    projections = detector.target_projections if transfer else detector.projections
    deployed = [classifier, projections, detector.graph]
    if transfer and detector.variant not in {"direct", "no_rectifier", "distill", "feature_align", "coral"}:
        deployed.append(detector.rectifiers)
    if source_guided:
        deployed += [detector.source_detector.backbone, detector.source_detector.projections]
    parameters = {id(p): p for module in deployed for p in module.parameters()}

    def predict(batch):
        features = classifier.forward_features(batch)
        logits = classifier.logits_from_last_stage(features[-1])
        nodes = detector.project_features(features)
        output = detector.from_target_nodes(batch, nodes) if transfer else detector.graph(nodes)
        return logits, output

    benchmarks = []
    for batch_size in sorted({1, len(images)}):
        batch = images[:batch_size]
        for _ in range(5):
            predict(batch)
        sync()
        baseline = torch.cuda.memory_allocated(device) if uses_cuda else None
        if uses_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        samples = []
        for _ in range(20):
            start = time.perf_counter()
            predict(batch)
            sync()
            samples.append((time.perf_counter() - start) * 1000)
        median = statistics.median(samples)
        benchmarks.append({
            "batch_size": batch_size,
            "median_ms": median,
            "p95_ms": statistics.quantiles(samples, n=100, method="inclusive")[94],
            "images_per_second": batch_size * 1000 / median,
            "peak_incremental_cuda_bytes": (
                torch.cuda.max_memory_allocated(device) - baseline if uses_cuda else None
            ),
        })

    # PyTorch reports FLOPs for supported convolution and matrix operations only.
    # Run once outside the latency measurements.
    profiler_context = (
        torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True)
        if device.startswith(("cuda", "cpu")) else nullcontext(None)
    )
    with profiler_context as profiler:
        predict(images[:1])
    metrics = {
        "device": torch.cuda.get_device_name(device) if uses_cuda else device,
        "latency": benchmarks,
        "parameters": sum(p.numel() for p in parameters.values()),
        "parameter_bytes": sum(p.numel() * p.element_size() for p in parameters.values()),
        "profiled_flops_per_image": None if profiler is None else sum(e.flops for e in profiler.key_averages()),
    }
    if source_guided:
        nodes = detector.target_nodes(images)
        reference = detector.source_detector.nodes(images)
        residual = torch.stack([
            rectifier(nodes[:, i], reference[:, i])
            for i, rectifier in enumerate(detector.rectifiers)
        ], dim=1)
        correction = detector.rectifier_scale * residual.tanh()
        metrics["node_diagnostics"] = {
            "examples": len(images),
            "mean_l2_to_source_before": float((nodes - reference).norm(dim=-1).mean()),
            "mean_l2_to_source_after": float((nodes + correction - reference).norm(dim=-1).mean()),
            "mean_abs_correction": float(correction.abs().mean()),
            "max_abs_correction": float(correction.abs().max()),
            "fraction_near_bound": float((residual.tanh().abs() >= 0.95).float().mean()),
        }
    return metrics
