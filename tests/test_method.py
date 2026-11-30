import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from recast.detector import DynamicGraphHead, DetectorOutput, SourceDetector, TransferDetector, detector_trainable
from recast.training import _detector_loss, _weak_augment, train_classifier
from recast.utils import seed_everything, atomic_torch_save
from test_torch_smoke import TinyFeatureBackbone


class MethodTests(unittest.TestCase):
    def test_graph_equations_including_zero_and_negative_affinity(self):
        graph = DynamicGraphHead(2, 3, 1, 0).double()
        with torch.no_grad():
            graph.layers[0].self_linear.weight.copy_(torch.eye(2))
            graph.layers[0].neighbor_linear.weight.copy_(torch.eye(2))
            graph.gate.weight.zero_()
            graph.gate.bias.zero_()
        nodes = torch.tensor([[[1., 0.], [-1., 0.], [0., 0.]]], dtype=torch.double)
        out = graph(nodes)
        torch.testing.assert_close(out.adjacency, torch.eye(3, dtype=torch.double)[None])
        h = F.gelu(2 * nodes)
        expected = torch.cat([h.mean(1), h.max(1).values, torch.eye(3, dtype=torch.double).flatten()[None], torch.zeros(1, 1, dtype=torch.double)], 1)
        torch.testing.assert_close(out.representation, expected)
        self.assertEqual(out.energy.item(), 0)
        # Parallel unequal nodes produce nonzero final-state energy.
        nodes = torch.tensor([[[1., 0.], [2., 0.], [0., 1.]]], dtype=torch.double)
        out = graph(nodes)
        v = nodes[0] / (nodes[0].norm(dim=1, keepdim=True) + 1e-8)
        a = (v @ v.T).clamp_min(0) + torch.eye(3, dtype=torch.double)
        a /= a.sum(1, keepdim=True)
        h = F.gelu(nodes[0] + a @ nodes[0])
        energy = sum(a[i, j] * (h[i] - h[j]).square().sum() for i in range(3) for j in range(3)) / 3
        torch.testing.assert_close(out.energy[0], energy)

    def test_objective_exact_coefficients(self):
        def output(z, energy):
            return DetectorOutput(torch.zeros(1), torch.tensor([z]), torch.tensor([energy]), torch.empty(0))
        clean, aug, adv = output([0., 0.], 1.), output([.3, .4], 0.), output([.3, 0.], 1.25)
        settings = dict(contrastive_margin=1., contrastive_weight=.1, energy_margin=1., energy_weight=.0001)
        expected = torch.log(torch.tensor(2.)) + .1 * (.25 + .7 ** 2) + .0001 * .75
        torch.testing.assert_close(_detector_loss(clean, aug, adv, settings), expected)

    def test_pixel_space_padding_and_svhn_no_flip(self):
        mean, std = (.4, .5, .6), (.2, .3, .4)
        pixels = torch.arange(64).reshape(1, 1, 8, 8).expand(1, 3, -1, -1) / 64
        m, s = torch.tensor(mean)[None, :, None, None], torch.tensor(std)[None, :, None, None]
        with patch('recast.training.torch.randint', return_value=torch.tensor([0, 0])), patch('recast.training.torch.rand', side_effect=AssertionError('SVHN must not flip')):
            augmented = _weak_augment((pixels - m) / s, mean, std, horizontal_flip=False)
        expected = F.pad(pixels, (4, 4, 4, 4))[:, :, :8, :8]
        torch.testing.assert_close(augmented * s + m, expected)

    def test_transfer_frozen_components_detach_and_residual_bound(self):
        source = SourceDetector(TinyFeatureBackbone(), 8, 1, .1)
        transfer = TransferDetector(source, TinyFeatureBackbone(), (4, 4, 4, 4), 8, 4, .1, 'recast')
        detector_trainable(transfer)
        self.assertFalse(source.training)
        self.assertFalse(source.graph.training)
        self.assertFalse(transfer.target_backbone.training)
        before = {k: v.clone() for k, v in source.state_dict().items()}
        captured = []
        hook = source.graph.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
        x = torch.rand(2, 3, 8, 8, requires_grad=True)
        raw = transfer.target_nodes(x)
        out = transfer(x)
        hook.remove()
        self.assertLessEqual((captured[0] - raw).abs().max().item(), .100001)
        out.logit.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(all(p.grad is None for p in source.parameters()))
        self.assertTrue(any(p.grad is not None for p in transfer.rectifiers.parameters()))
        optimizer = torch.optim.AdamW(transfer.adaptable_parameters(), lr=.01)
        optimizer.step()
        for key, value in source.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_epoch_resume_matches_uninterrupted_training(self):
        def setup():
            seed_everything(22)
            model = nn.Sequential(nn.Linear(3, 8), nn.Dropout(.2), nn.Linear(8, 2))
            ds = TensorDataset(torch.randn(12, 3), torch.arange(12) % 2)
            loader = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(11))
            return model, loader
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, loader = setup()
            train_classifier(model, loader, loader, 3, .01, 0, 'cpu', root/'a/best.pt', root/'a/last.pt')
            expected = copy.deepcopy(model.state_dict())
            model, loader = setup()
            def save_then_interrupt(path, payload):
                atomic_torch_save(path, payload)
                if path.name == 'last.pt' and payload['epoch'] == 0:
                    raise InterruptedError()
            with patch('recast.training.atomic_torch_save', side_effect=save_then_interrupt), self.assertRaises(InterruptedError):
                train_classifier(model, loader, loader, 3, .01, 0, 'cpu', root/'b/best.pt', root/'b/last.pt')
            model, loader = setup()
            train_classifier(model, loader, loader, 3, .01, 0, 'cpu', root/'b/best.pt', root/'b/last.pt')
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
