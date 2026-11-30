import json
from unittest.mock import patch
import tempfile
import unittest
from pathlib import Path

from recast.results import ResultStore


class ResultStoreTests(unittest.TestCase):
    def test_resume_and_three_seed_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ResultStore(root / "results.json", root / "run", [11, 22, 33])
            for seed, auc in [(11, 0.7), (22, 0.8), (33, 0.9)]:
                record = {
                    "dataset": "cifar10",
                    "transfer": "r18_to_r34",
                    "source_model": "resnet18",
                    "target_model": "resnet34",
                    "fraction": 0.1,
                    "variant": "recast",
                    "attack": "pgd20",
                    "seed": seed,
                    "roc_auc": auc,
                    "detection_accuracy": auc,
                    "clean_classifier_accuracy": 0.9,
                    "adversarial_classifier_accuracy": 0.1,
                    "eval_examples": 10,
                    "run_fingerprint": "abc",
                }
                store.write(f"key-{seed}", record)
            store = ResultStore(root / "results.json", root / "run", [11, 22, 33])
            self.assertTrue(store.completed("key-22"))
            self.assertEqual(store.read("key-22")["seed"], 22)
            with (root / "results.json").open(newline="", encoding="utf-8") as stream:
                document = json.load(stream)
                rows = document["runs"]["run"]["summaries"]
            mean = next(row for row in rows if row["record_type"] == "mean")
            self.assertEqual(mean["status"], "complete")
            self.assertEqual(int(mean["n_seeds"]), 3)
            self.assertAlmostEqual(float(mean["roc_auc"]), 0.8)

    def test_interrupted_atomic_save_preserves_previous_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ResultStore(root / "results.json", root / "run", [11, 22, 33], ["a", "b"])
            record = dict(seed=11, roc_auc=.8, detection_accuracy=.7,
                          clean_classifier_accuracy=.9, adversarial_classifier_accuracy=.1)
            store.write("a", record)
            before = (root / "results.json").read_bytes()
            with patch('recast.utils.os.replace', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                store.write("b", record)
            self.assertEqual((root / "results.json").read_bytes(), before)
            self.assertFalse(store.completed("b"))
            resumed = ResultStore(root / "results.json", root / "run", [11, 22, 33], ["a", "b"])
            self.assertTrue(resumed.completed("a"))
            self.assertFalse(resumed.completed("b"))
            self.assertEqual(resumed.run["progress"]["completed_experiments"], 1)
            resumed.write("b", record)
            self.assertEqual(resumed.run["progress"]["status"], "complete")

    def test_other_protocol_results_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a = ResultStore(root / "results.json", root / "a", [11, 22, 33])
            a.aggregate()
            b = ResultStore(root / "results.json", root / "b", [11, 22, 33])
            b.aggregate()
            self.assertEqual(set(json.loads((root / "results.json").read_text())["runs"]), {"a", "b"})

    def test_corrupt_results_fail_instead_of_rerunning(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "results.json").write_text("{broken")
            with self.assertRaises(json.JSONDecodeError):
                ResultStore(root / "results.json", root / "run", [11, 22, 33])


if __name__ == "__main__":
    unittest.main()
