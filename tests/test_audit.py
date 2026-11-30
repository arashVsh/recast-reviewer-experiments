import copy
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from recast.attacks import projected_attack
from recast.config import load_config, validate_config, Experiment
from recast.cli import main
from recast.data import DatasetRepository
from recast.detector import SourceDetector, TransferDetector, DetectorOutput
from recast.metrics import roc_auc
from recast.results import ResultStore
from recast.training import evaluate_detector
from recast.utils import exclusive_lock, seed_everything
from test_torch_smoke import TinyFeatureBackbone


class AuditTests(unittest.TestCase):
    def test_whitebox_gradient_matches_finite_difference_through_source(self):
        torch.manual_seed(11)
        source = SourceDetector(TinyFeatureBackbone(), 8, 1, 0).double()
        detector = TransferDetector(source, TinyFeatureBackbone().double(),
                                    (4, 4, 4, 4), 8, 4, .1, "recast").double().eval()
        # Isolate the reference dependence; a detached source produces zero
        # input derivative here even though the forward value depends on x.
        with patch.object(detector, "target_nodes", side_effect=lambda x: torch.zeros(
                len(x), 4, 8, dtype=x.dtype, device=x.device)):
            x = torch.rand(2, 3, 8, 8, dtype=torch.double, requires_grad=True)
            direction = torch.randn_like(x)
            value = detector(x).logit.sum()
            derivative = torch.autograd.grad(value, x)[0]
            h = 1e-5
            with torch.no_grad():
                numerical = (detector(x + h * direction).logit.sum()
                             - detector(x - h * direction).logit.sum()) / (2 * h)
            torch.testing.assert_close((derivative * direction).sum(), numerical,
                                       rtol=1e-4, atol=1e-9)
            self.assertGreater(abs(numerical.item()), 1e-9)
            self.assertTrue(all(p.grad is None for p in source.parameters()))

    def test_no_reference_ablation_does_not_execute_source(self):
        source = SourceDetector(TinyFeatureBackbone(), 8, 1, 0)
        detector = TransferDetector(source, TinyFeatureBackbone(), (4, 4, 4, 4),
                                    8, 4, .1, "no_source_reference").eval()
        with patch.object(source, "nodes", side_effect=AssertionError("unused reference branch")):
            detector(torch.rand(2, 3, 8, 8))

    def test_iterative_attack_keeps_stronger_earlier_point(self):
        x = torch.full((2, 1, 1, 1), .2)
        def objective(candidate, *args, **kwargs):
            return -(candidate.flatten(1).mean(1) - .4).square()
        with patch("recast.attacks._objective", side_effect=objective):
            result = projected_attack(x, torch.zeros(2, dtype=torch.long), None, None,
                                      (0.,), (1.,), .8, .3, 2, random_start=False)
        torch.testing.assert_close(result, torch.full_like(result, .5))

    def test_auc_uses_logits_and_evaluation_preserves_trainability(self):
        class SaturatedDetector(nn.Module):
            def forward(self, x):
                logit = 100 + x.flatten(1).mean(1)
                return DetectorOutput(logit, logit[:, None], logit, logit[:, None, None])
        classifier = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 2))
        loader = DataLoader(TensorDataset(torch.zeros(2, 3, 4, 4), torch.zeros(2, dtype=torch.long)), batch_size=2)
        with patch("recast.training.generate_attack", side_effect=lambda name, x, *args: x + 1):
            metrics = evaluate_detector(SaturatedDetector(), classifier, loader, "fgsm",
                                        (0.,) * 3, (1.,) * 3, {"epsilon": 1.0}, "cpu")
        self.assertEqual(metrics["roc_auc"], 1.)
        self.assertEqual(metrics["detection_accuracy"], .5)
        self.assertTrue(all(p.requires_grad for p in classifier.parameters()))

    def test_invalid_auc_fails_instead_of_emitting_plausible_value(self):
        for labels, scores in [([0, 1], [0., math.nan]), ([0, 1], [0., math.inf]),
                               ([0, 2], [0., 1.])]:
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                roc_auc(labels, scores)

    def test_process_lock_excludes_second_writer_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.lock"
            with self.assertRaises(InterruptedError):
                with exclusive_lock(path):
                    with self.assertRaises(RuntimeError):
                        with exclusive_lock(path):
                            self.fail("second writer acquired lock")
                    raise InterruptedError()
            with exclusive_lock(path):
                pass

    def test_stale_writer_cannot_overwrite_new_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = ResultStore(root / "results.json", root / "a", [11])
            b = ResultStore(root / "results.json", root / "b", [11])
            a.aggregate()
            before = (root / "results.json").read_bytes()
            with self.assertRaisesRegex(RuntimeError, "another writer"):
                b.aggregate()
            self.assertEqual((root / "results.json").read_bytes(), before)

    def test_config_rejects_invalid_values_before_training(self):
        base = load_config(Path(__file__).parents[1] / "configs/full.toml")
        for table, key, value in [("attack", "train_steps", 0), ("attack", "epsilon", math.nan),
                                  ("training", "detector_lr", -1), ("model", "node_dim", 1.5),
                                  ("model", "graph_dropout", 1), ("runtime", "workers", 1.5)]:
            config = copy.deepcopy(base)
            config.raw[table][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(config)

    def test_output_location_does_not_change_protocol_identity(self):
        config = load_config(Path(__file__).parents[1] / "configs/full.toml")
        before = config.fingerprint
        config.raw["paths"]["results"] = "elsewhere/results.json"
        self.assertEqual(before, config.fingerprint)
        config.raw["attack"]["epsilon"] /= 2
        self.assertNotEqual(before, config.fingerprint)

    def test_close_fractions_have_distinct_resume_keys(self):
        config = load_config(Path(__file__).parents[1] / "configs/full.toml")
        a = Experiment("cifar10", config.transfers[0], .01000001, "recast", 11, "fgsm")
        b = Experiment("cifar10", config.transfers[0], .01000002, "recast", 11, "fgsm")
        self.assertNotEqual(a.key, b.key)

    def test_large_evaluation_seed_is_supported(self):
        seed_everything(2**32 + 33)

    def test_dataset_views_share_storage(self):
        raw = TensorDataset(torch.rand(10, 3, 32, 32), torch.arange(10))
        with patch("recast.data._official_parts", return_value=[raw]) as load:
            repository = DatasetRepository("cifar10", Path("."), 2026)
        self.assertEqual(load.call_count, 1)
        self.assertIs(repository.train_dataset.dataset, repository.eval_dataset.dataset)

    def test_aggregation_honors_runtime_overrides(self):
        config = load_config(Path(__file__).parents[1] / "configs/full.toml")
        with tempfile.TemporaryDirectory() as directory:
            config.raw["paths"]["results"] = str(Path(directory) / "results.json")
            original = config.fingerprint
            with patch("recast.cli.load_config", return_value=config), \
                    patch("recast.results.ResultStore") as store, \
                    patch("recast.reporting.write_report"):
                main(["aggregate", "--max-eval-samples", "17", "--workers", "2"])
            self.assertEqual(config.raw["runtime"]["max_eval_samples"], 17)
            self.assertEqual(config.raw["runtime"]["workers"], 2)
            self.assertNotEqual(config.fingerprint, original)
            self.assertEqual(store.call_args.args[1].name, config.fingerprint)


if __name__ == "__main__":
    unittest.main()
