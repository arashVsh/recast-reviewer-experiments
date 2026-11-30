from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from recast.config import REVIEW_VARIANTS, load_config
from recast.backbones import FeatureBackbone
from recast.detector import SourceDetector, TransferDetector
from recast.metrics import low_fpr_metrics
from recast.runner import ProjectRunner
from recast.training import evaluate_detector
from test_pipeline import NamedTinyBackbone, TinyRepository
from test_torch_smoke import TinyFeatureBackbone


ROOT = Path(__file__).parents[1]


def test_default_protocol_keeps_entire_submitted_matrix():
    spec = spec_from_file_location("run_study", ROOT / "run_study.py")
    launcher = module_from_spec(spec)
    spec.loader.exec_module(launcher)
    core, larger = launcher.protocols()
    submitted = load_config(ROOT / "configs" / "full.toml")
    core_keys = {case.key for case in core.experiments()}
    assert len(core_keys) == 3936
    assert {case.key for case in submitted.experiments()} <= core_keys
    assert core.seeds == larger.seeds == submitted.seeds == (11, 22, 33)
    assert len(larger.experiments()) == 144


def test_frozen_source_participates_in_eval_input_gradient():
    target = TinyFeatureBackbone()
    source = SourceDetector(TinyFeatureBackbone(), 8, 1, 0.0)
    detector = TransferDetector(source, target, target.stage_channels, 8, 4, 0.1, "recast")
    images = torch.rand(2, 3, 8, 8, requires_grad=True)
    # Bypass target features to isolate the input-dependent source contribution.
    target_nodes = detector.target_nodes(images).detach()
    detector.train()
    assert torch.autograd.grad(
        detector.from_target_nodes(images, target_nodes).logit.sum(), images, allow_unused=True,
    )[0] is None
    detector.eval()
    gradient = torch.autograd.grad(
        detector.from_target_nodes(images, target_nodes).logit.sum(), images,
    )[0]
    assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)
    assert all(not p.requires_grad for p in source.parameters())


def test_tpr_caps_keep_ties_intact():
    metrics = low_fpr_metrics([0.5] * 100, [0.8, 0.5, 0.1])
    assert metrics["tpr_at_fpr_0p01"] == 1 / 3
    assert metrics["empirical_fpr_0p01"] == 0


def test_stress_budget_and_prefix_use_same_samples():
    backbone = TinyFeatureBackbone().eval()
    detector = SourceDetector(backbone, 8, 1, 0.0).eval()
    loader = DataLoader(TensorDataset(torch.rand(8, 3, 8, 8), torch.arange(8) % 2), batch_size=4)
    cfg = load_config(ROOT / "configs" / "full.toml")
    settings = {**cfg.raw["attack"], "stress_steps": [1, 2], "stress_restarts": 2}
    result = evaluate_detector(detector, backbone, loader, "pgd_stress_w0p25",
                               [0] * 3, [1] * 3, settings, "cpu", submitted_prefix=4)
    assert result["eval_examples"] == 8
    assert result["submitted_1024"]["eval_examples"] == 4
    assert len(result["convergence"]) == 4
    assert result["max_pixel_linf"] <= settings["epsilon"] + 1e-5


def test_swin_stages_reproduce_classifier_logits():
    classifier = FeatureBackbone("swin_t", 101).eval()
    images = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        stages = classifier.forward_features(images)
        actual = classifier.logits_from_last_stage(stages[-1])
        expected = classifier(images)
    assert [stage.shape[1] for stage in stages] == list(classifier.stage_channels)
    torch.testing.assert_close(actual, expected)


def test_reviewer_variants_save_profile_and_resume(tmp_path):
    class ProfiledBackbone(NamedTinyBackbone):
        def logits_from_last_stage(self, features):
            return self.classifier(features.mean(dim=(2, 3)))

    cfg = load_config(ROOT / "configs" / "full.toml")
    cfg.datasets = ("cifar10",)
    cfg.transfers = cfg.transfers[:1]
    cfg.seeds, cfg.fractions, cfg.attacks = (11,), (0.01,), ("fgsm",)
    cfg.variants = ("recast", "target_only", *sorted(REVIEW_VARIANTS))
    cfg.raw["paths"] = {name: str(tmp_path / name) for name in ("data", "artifacts")}
    cfg.raw["paths"]["results"] = str(tmp_path / "results.json")
    cfg.raw["runtime"].update(max_eval_samples=8, submitted_prefix=4,
                              profile_inference=True, download=False,
                              minimum_classifier_validation_accuracy=0.0)
    cfg.raw["model"].update(node_dim=8, graph_layers=1, rectifier_hidden_dim=4)
    for section in ("classifier_epochs", "source_detector_epochs", "adaptation_epochs_by_dataset"):
        cfg.raw["training"][section]["cifar10"] = 1
    cfg.raw["attack"].update(train_steps=1, validation_steps=1)
    with patch("recast.runner.FeatureBackbone", ProfiledBackbone), \
            patch("recast.runner.DatasetRepository", TinyRepository):
        runner = ProjectRunner(cfg, device_override="cpu")
        runner.run()
        records = runner.result_store.records()
        assert len(records) == len(cfg.variants)
        assert all(r["target_training"]["updates"] == 2 for r in records)
        assert all(r["submitted_1024"]["eval_examples"] == 4 for r in records)
        assert all(r["inference"]["profiled_flops_per_image"] > 0 for r in records)
        with patch("recast.runner.evaluate_detector", side_effect=AssertionError("repeated evaluation")):
            resumed = ProjectRunner(cfg, device_override="cpu")
            resumed.run()
        assert resumed.result_store.records() == records
