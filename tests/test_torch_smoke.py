import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from recast.attacks import generate_attack
from recast.backbones import FeatureBackbone
from recast.config import Experiment, load_config
from recast.detector import DetectorOutput, SourceDetector, TransferDetector
from recast.metrics import roc_auc
from recast.results import ResultStore
from recast.runner import ProjectRunner
from recast.training import train_classifier, train_detector


class TinyDetector(nn.Module):
    def forward(self, images):
        logit = images.mean(dim=(1, 2, 3))
        return DetectorOutput(logit, logit[:, None], logit, logit[:, None, None])


class TinyFeatureBackbone(nn.Module):
    stage_channels = (4, 4, 4, 4)

    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(3, 4, 3, padding=1)
        self.classifier = nn.Linear(4, 2)

    def forward_features(self, images):
        feature = torch.relu(self.features(images))
        return [feature, feature, feature, feature]

    def forward(self, images):
        feature = self.forward_features(images)[-1].mean(dim=(2, 3))
        return self.classifier(feature)


class TorchSmokeTests(unittest.TestCase):
    def test_backbone_feature_contracts(self):
        images = torch.randn(1, 3, 32, 32)
        for name in ("resnet18", "resnet34", "mobilenet_v2"):
            model = FeatureBackbone(name).eval()
            with torch.no_grad():
                features = model.forward_features(images)
                logits = model(images)
            self.assertEqual(
                [item.shape[1] for item in features], list(model.stage_channels)
            )
            self.assertEqual(logits.shape, (1, 10))

    def test_source_and_transfer_detector_backward(self):
        images = torch.randn(2, 3, 32, 32)
        source = SourceDetector(FeatureBackbone("resnet18"), 16, 2, 0.1)
        output = source(images)
        self.assertEqual(output.logit.shape, (2,))
        output.logit.sum().backward()
        self.assertIsNotNone(source.projections[0].linear.weight.grad)
        self.assertIsNone(source.backbone.network.conv1.weight.grad)

        transfer = TransferDetector(
            source,
            FeatureBackbone("resnet34"),
            (64, 128, 256, 512),
            node_dim=16,
            rectifier_hidden_dim=8,
            rectifier_scale=0.1,
            variant="recast",
        )
        transferred = transfer(images)
        self.assertEqual(transferred.logit.shape, (2,))

    def test_all_adaptive_attack_shapes_and_bounds(self):
        classifier = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 2))
        detector = TinyDetector()
        images = torch.rand(2, 3, 4, 4)
        labels = torch.tensor([0, 1])
        settings = {
            "epsilon": 0.1,
            "step_size": 0.04,
            "pgd_steps": 2,
            "apgd_style_steps": 3,
            "cw_steps": 2,
            "classifier_weight": 1.0,
            "detector_weight": 1.0,
        }
        for name in ("pgd20", "fgsm", "apgd_style", "cw"):
            result = generate_attack(
                name,
                images,
                labels,
                classifier,
                detector,
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                settings,
            )
            self.assertEqual(result.shape, images.shape)
            self.assertLessEqual(float((result - images).abs().max()), 0.100001)
            self.assertGreaterEqual(float(result.min()), 0.0)
            self.assertLessEqual(float(result.max()), 1.0)

    def test_auc_with_ties(self):
        self.assertAlmostEqual(roc_auc([0, 1, 0, 1], [0.1, 0.9, 0.5, 0.5]), 0.875)

    def test_training_completion_marker_distinguishes_best_from_done(self):
        inputs = torch.randn(8, 4)
        labels = torch.randint(0, 2, (8,))
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            best, last = root / "best.pt", root / "last.pt"
            train_classifier(
                nn.Linear(4, 2), loader, loader, 1, 0.01, 0.0, "cpu", best, last
            )
            complete = root / "complete.json"
            self.assertTrue(complete.exists())
            complete.unlink()
            # Simulate interruption after the final epoch save but before the
            # completion marker. This must finalize, not treat best.pt as done.
            train_classifier(
                nn.Linear(4, 2), loader, loader, 1, 0.01, 0.0, "cpu", best, last
            )
            self.assertTrue(complete.exists())

    def test_detector_training_checkpoint_smoke(self):
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        backbone = TinyFeatureBackbone()
        detector = SourceDetector(backbone, node_dim=8, graph_layers=1, dropout=0.0)
        training_settings = {
            "detector_lr": 0.001,
            "detector_weight_decay": 0.0,
            "gradient_clip": 1.0,
            "contrastive_margin": 1.0,
            "contrastive_weight": 0.1,
            "energy_margin": 1.0,
            "energy_weight": 0.0001,
        }
        attack_settings = {
            "epsilon": 0.1,
            "step_size": 0.05,
            "train_steps": 1,
            "validation_steps": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_detector(
                detector,
                backbone,
                loader,
                loader,
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                epochs=1,
                training_settings=training_settings,
                attack_settings=attack_settings,
                device="cpu",
                best_path=root / "best.pt",
                last_path=root / "last.pt",
            )
            self.assertTrue((root / "best.pt").exists())
            self.assertTrue((root / "complete.json").exists())

    def test_direct_results_are_reused_across_fractions_with_provenance(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "full.toml")
        transfer = config.transfers[0]
        canonical = Experiment(
            "cifar10", transfer, config.fractions[0], "direct", 11, "pgd20"
        )
        later = Experiment("cifar10", transfer, 0.10, "direct", 11, "pgd20")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ResultStore(root / "results.json", root / "run", config.seeds)
            store.write(
                canonical.key,
                {
                    "dataset": "cifar10",
                    "transfer": transfer.name,
                    "source_model": transfer.source,
                    "target_model": transfer.target,
                    "fraction": canonical.fraction,
                    "variant": "direct",
                    "attack": "pgd20",
                    "seed": 11,
                    "roc_auc": 0.5,
                    "detection_accuracy": 0.5,
                    "clean_classifier_accuracy": 0.9,
                    "adversarial_classifier_accuracy": 0.1,
                    "eval_examples": 10,
                    "run_fingerprint": config.fingerprint,
                },
            )
            runner = ProjectRunner.__new__(ProjectRunner)
            runner.config = config
            runner.result_store = store
            self.assertEqual(
                runner._reuse_fraction_independent_direct_results([later]), []
            )
            reused = store.read(later.key)
            self.assertEqual(reused["reused_from"], canonical.key)
            self.assertEqual(reused["fraction"], 0.10)

    def test_paired_variants_share_evaluation_randomness(self):
        config = load_config(Path(__file__).parents[1] / "configs" / "preview.toml")
        transfer = config.transfers[0]
        recast = Experiment(
            "cifar10", transfer, 0.05, "recast", 11, "pgd20"
        )
        target_only = Experiment(
            "cifar10", transfer, 0.05, "target_only", 11, "pgd20"
        )
        different_attack = Experiment(
            "cifar10", transfer, 0.05, "recast", 11, "cw"
        )
        self.assertEqual(
            ProjectRunner._evaluation_seed(recast),
            ProjectRunner._evaluation_seed(target_only),
        )
        self.assertNotEqual(
            ProjectRunner._evaluation_seed(recast),
            ProjectRunner._evaluation_seed(different_attack),
        )


if __name__ == "__main__":
    unittest.main()
