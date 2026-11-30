import unittest
from pathlib import Path

from recast.config import ABLATION_VARIANTS, load_config, matrix_summary


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path(__file__).parents[1] / "configs" / "full.toml")

    def test_full_matrix_is_rectangular(self):
        summary = matrix_summary(self.config)
        self.assertEqual(summary["evaluation_rows"], 2700)
        self.assertEqual(self.config.seeds, (11, 22, 33))

    def test_every_ablation_has_identical_axes(self):
        experiments = self.config.experiments()
        axes = {}
        for variant in ABLATION_VARIANTS:
            axes[variant] = {
                (e.dataset, e.transfer.name, e.attack, e.seed, e.fraction)
                for e in experiments
                if e.variant == variant
            }
        first = axes["recast"]
        self.assertTrue(first)
        for value in axes.values():
            self.assertEqual(value, first)

    def test_three_day_preset_keeps_the_full_matrix(self):
        fast = load_config(Path(__file__).parents[1] / "configs" / "three_day.toml")
        self.assertEqual(matrix_summary(fast)["evaluation_rows"], 2700)
        self.assertEqual(fast.seeds, (11, 22, 33))
        self.assertEqual(fast.datasets, self.config.datasets)
        self.assertEqual(fast.attacks, self.config.attacks)
        self.assertEqual(fast.transfers, self.config.transfers)
        self.assertLessEqual(int(fast.raw["runtime"]["max_eval_samples"]), 1024)
        preview = load_config(
            Path(__file__).parents[1] / "configs" / "preview.toml"
        )
        self.assertEqual(fast.fingerprint, preview.fingerprint)

    def test_preview_uses_one_seed_and_keeps_every_other_axis(self):
        preview = load_config(Path(__file__).parents[1] / "configs" / "preview.toml")
        self.assertEqual(preview.seeds, (11,))
        self.assertEqual(matrix_summary(preview)["evaluation_rows"], 900)
        self.assertEqual(preview.datasets, self.config.datasets)
        self.assertEqual(preview.attacks, self.config.attacks)
        self.assertEqual(preview.transfers, self.config.transfers)
        runtime = preview.raw["runtime"]
        self.assertEqual(int(runtime["max_classifier_batches_per_epoch"]), 0)
        self.assertEqual(int(runtime["max_classifier_validation_samples"]), 0)
        self.assertGreater(int(runtime["max_eval_samples"]), 512)
        self.assertEqual(preview.classifier_epochs("svhn", "resnet18"), 80)
        self.assertEqual(preview.classifier_epochs("stl10", "resnet18"), 40)
        self.assertEqual(preview.classifier_epochs("stl10", "mobilenet_v2"), 120)
        self.assertEqual(int(runtime["detector_validation_interval"]), 1)
        self.assertEqual(
            preview.training_value("source_detector_epochs", "svhn"), 30
        )
        self.assertEqual(
            preview.training_value("adaptation_epochs_by_dataset", "svhn"), 30
        )

if __name__ == "__main__":
    unittest.main()
