"""Reproduce the submission and run the reviewer-requested comparisons."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from recast.config import REVIEW_VARIANTS, Transfer, load_config, matrix_summary, validate_config


def protocols():
    original = load_config(ROOT / "configs" / "full.toml")
    original.raw["runtime"].update(
        review_matrix=True, profile_inference=True, submitted_prefix=1024, max_eval_samples=4096,
    )
    original.variants += tuple(sorted(REVIEW_VARIANTS))
    original.raw["variants"] = list(original.variants)
    original.raw["attack"].update(
        stress_steps=[20, 50, 100], stress_restarts=3, stress_max_eval_samples=1024,
    )
    original.raw["training"].update(
        distill_temperature=2.0, distill_weight=1.0, alignment_weight=1.0, coral_weight=10.0,
    )
    original.raw["study"] = "submitted_matrix_with_reviewer_extensions"
    validate_config(original)

    larger = copy.deepcopy(original)
    larger.datasets = ("food101",)
    larger.transfers = (Transfer("r18_to_swin_t", "resnet18", "swin_t"),)
    larger.fractions = (0.01, 0.25, 1.0)
    larger.variants = ("recast", "target_only", "graph_free", "fresh_graph")
    larger.raw.update(
        study="larger_images_and_vision_transformer",
        datasets=list(larger.datasets), fractions=list(larger.fractions),
        variants=list(larger.variants), transfers=[vars(t) for t in larger.transfers],
    )
    larger.raw["runtime"].update(
        batch_size=16, review_matrix=False, submitted_prefix=0,
        max_classifier_validation_samples=4096, max_eval_samples=2048,
    )
    larger.raw["training"]["classifier_lr"] = 0.01
    for name, epochs in (("classifier_epochs", 5), ("source_detector_epochs", 10),
                         ("adaptation_epochs_by_dataset", 5)):
        larger.raw["training"][name]["food101"] = epochs
    validate_config(larger)
    return original, larger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="List evaluation counts without loading PyTorch.")
    parser.add_argument("--data-dir", type=Path, help="Optional existing torchvision dataset directory.")
    args = parser.parse_args()
    if args.plan:
        for cfg in protocols():
            print(cfg.raw["study"], json.dumps(matrix_summary(cfg)))
        return
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from recast.runner import ProjectRunner
    from recast.utils import choose_device

    device = choose_device("auto")
    if not device.startswith("cuda"):
        raise SystemExit("A CUDA-enabled PyTorch installation and visible NVIDIA GPU are required.")
    try:
        for cfg in protocols():
            if args.data_dir is not None:
                cfg.raw["paths"]["data"] = str(args.data_dir.resolve())
            ProjectRunner(cfg, device_override=device).run()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. Run the same command to resume.")


if __name__ == "__main__":
    main()
