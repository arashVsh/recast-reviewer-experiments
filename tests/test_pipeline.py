import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from recast.config import load_config, Transfer
from recast.data import DataBundle, download_dataset, fractional_indices, split_indices
from recast.reporting import confirmation_endpoint, summarize
from recast.runner import ProjectRunner
from recast.training import evaluate_detector
from test_torch_smoke import TinyFeatureBackbone


class NamedTinyBackbone(TinyFeatureBackbone):
    def __init__(self, name, num_classes=10):
        super().__init__()


class TinyRepository:
    def __init__(self, *args, **kwargs):
        generator = torch.Generator().manual_seed(7)
        self.dataset = TensorDataset(torch.rand(8, 3, 8, 8, generator=generator), torch.arange(8) % 2)

    def bundle(self, batch_size, workers, seed, fraction=1.):
        loader = DataLoader(self.dataset, batch_size=4, generator=torch.Generator().manual_seed(seed))
        return DataBundle(loader, loader, loader, (0., 0., 0.), (1., 1., 1.))


class PipelineTests(unittest.TestCase):
    def test_download_dispatch_checks_all_labeled_parts(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, constructor in [('cifar10', 'CIFAR10'), ('stl10', 'STL10'), ('svhn', 'SVHN')]:
                with patch('recast.data.datasets.' + constructor) as dataset:
                    download_dataset(name, Path(directory))
                    self.assertEqual(dataset.call_count, 2)
                    self.assertTrue(all(c.kwargs['download'] for c in dataset.call_args_list))

    def test_split_disjoint_complete_and_nested_subsets(self):
        train, val, test = split_indices(1000, 2026)
        self.assertEqual((len(train), len(val), len(test)), (700, 100, 200))
        self.assertEqual(len(set(train + val + test)), 1000)
        self.assertEqual(split_indices(1000, 2026), (train, val, test))
        self.assertTrue(set(fractional_indices(train, .01, 11)) <= set(fractional_indices(train, .1, 11)))

    def test_summaries_average_within_seed_before_standard_deviation(self):
        records = []
        for seed, values in [(11, [0., 1.]), (22, [.7, .9])]:
            for value in values:
                records.append(dict(seed=seed, variant='recast', roc_auc=value, detection_accuracy=value,
                                    clean_classifier_accuracy=value, adversarial_classifier_accuracy=value))
        row = summarize(records, ('variant',))[0]
        self.assertAlmostEqual(row['roc_auc_mean'], .65)
        self.assertAlmostEqual(row['roc_auc_std'], .3 / 2 ** .5)

    def test_confirmation_endpoint_uses_independent_seed_means(self):
        records = []
        for seed, delta in ((44, .03), (55, .06), (66, .09)):
            for dataset in ('cifar10', 'svhn'):
                common = dict(
                    dataset=dataset, transfer='r18_to_mobilenet_v2', fraction=.1,
                    attack='pgd20', seed=seed, detection_accuracy=.5,
                    clean_classifier_accuracy=.8, adversarial_classifier_accuracy=.2,
                )
                records.append(dict(common, variant='target_only', roc_auc=.7))
                records.append(dict(common, variant='recast', roc_auc=.7 + delta))
        endpoint = confirmation_endpoint(records)
        self.assertAlmostEqual(endpoint['mean_difference'], .06)
        self.assertEqual(endpoint['n_seeds'], 3)
        self.assertEqual(endpoint['n_conditions'], 2)
        self.assertEqual(endpoint['condition_wins'], 2)
        self.assertEqual(endpoint['positive_seeds'], 3)
        self.assertGreater(endpoint['two_sided_one_sample_t_p_value'], 0.)
        self.assertLess(endpoint['two_sided_one_sample_t_p_value'], 1.)

    def test_validation_audit_never_requests_test_loader(self):
        runner = ProjectRunner.__new__(ProjectRunner)
        runner.config = load_config(Path(__file__).parents[1] / 'configs/full.toml')
        with tempfile.TemporaryDirectory() as directory:
            runner.run_dir = Path(directory)
            with patch('recast.runner.torch.load', return_value={'validation_accuracy': .8}), patch.object(runner, '_bundle', side_effect=AssertionError('No test-data access')):
                runner._audit_all_classifiers()
            with patch('recast.runner.torch.load', return_value={'validation_accuracy': .4}), self.assertRaises(RuntimeError):
                runner._audit_all_classifiers()
            with patch('recast.runner.torch.load', return_value={'validation_accuracy': float('nan')}), self.assertRaises(RuntimeError):
                runner._audit_all_classifiers()

    def test_all_variants_attacks_reporting_and_completed_resume(self):
        config = load_config(Path(__file__).parents[1] / 'configs/full.toml')
        config.datasets, config.seeds, config.fractions = ('cifar10',), (11, 22, 33), (.5, 1.)
        config.transfers = (Transfer('r18_to_r34', 'resnet18', 'resnet34'),)
        config.raw['runtime'].update(batch_size=4, workers=0, max_eval_samples=4,
                                     minimum_classifier_validation_accuracy=0., max_detector_validation_samples=4,
                                     max_detector_batches_per_epoch=1)
        config.raw['model'].update(node_dim=8, graph_layers=1, rectifier_hidden_dim=4)
        for table in ('classifier_epochs', 'source_detector_epochs', 'adaptation_epochs_by_dataset'):
            config.raw['training'][table]['cifar10'] = 1
        config.raw['attack'].update(train_steps=1, validation_steps=1, pgd_steps=1, apgd_style_steps=2, cw_steps=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config.raw['paths'] = dict(data=str(root/'data'), artifacts=str(root/'artifacts'), results=str(root/'results.json'))
            with patch('recast.runner.FeatureBackbone', NamedTinyBackbone), patch('recast.runner.DatasetRepository', TinyRepository), patch('recast.runner.download_dataset') as download:
                runner = ProjectRunner(config, device_override='cpu')
                calls = 0
                def interrupt_second_evaluation(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise KeyboardInterrupt
                    return evaluate_detector(*args, **kwargs)
                with patch('recast.runner.evaluate_detector', side_effect=interrupt_second_evaluation), self.assertRaises(KeyboardInterrupt):
                    runner.run()
                saved = dict(runner.result_store.run['experiments'])
                self.assertEqual(len(saved), 1)
                runner = ProjectRunner(config, device_override='cpu')
                with patch('recast.runner.evaluate_detector', wraps=evaluate_detector) as evaluate:
                    runner.run()
                    self.assertEqual(evaluate.call_count, 107)
                for key, record in saved.items():
                    self.assertEqual(runner.result_store.read(key), record)
                self.assertEqual(len(runner.result_store.records()), 120)
                analysis = runner.run_dir / 'analysis'
                self.assertTrue((analysis/'figure7.png').exists())
                document = json.loads((root/'results.json').read_text())
                result = document['runs'][document['active_run']]
                self.assertEqual(result['progress']['status'], 'complete')
                self.assertEqual(result['expected_seeds'], [11, 22, 33])
                self.assertIn('table1', result['analysis']['tables'])
                self.assertFalse((runner.run_dir/'evaluations').exists())
                with patch('recast.runner.train_classifier', side_effect=AssertionError('retrained classifier')), patch('recast.runner.train_detector', side_effect=AssertionError('retrained detector')), patch('recast.runner.evaluate_detector', side_effect=AssertionError('repeated evaluation')):
                    ProjectRunner(config, device_override='cpu').run()


if __name__ == '__main__':
    unittest.main()
