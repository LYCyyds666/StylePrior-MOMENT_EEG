"""CPU regressions for the actual style-alignment method and config forwarding.

Definitions are lifted by AST to avoid importing optional MOMENT dependencies.
Run: python -B tests/test_style_alignment.py
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import json
import importlib
import sys
from types import ModuleType
from unittest.mock import mock_open, patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]


def method(relative, class_name, function_name, namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[function_name]


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2025)
        self.align = method('MoE_moment/momentfm/models/layers/SA_MoE.py',
                            'SA_MoE', '_apply_style_alignment', {'torch': torch, 'F': F})

    def test_affine_tags_normalization_and_gradients(self):
        for b, c in [(1, 3), (2, 3), (2, 16), (3, 16)]:
            with self.subTest(batch=b, channels=c):
                x = torch.randn(b*c, 8, 4, requires_grad=True)
                gamma = torch.randn(b, c, 4, requires_grad=True)
                beta = torch.randn(b, c, 4, requires_grad=True)
                actual = self.align(SimpleNamespace(num_channels=c), x, gamma, beta,
                                    b, b*c, 8, 4)
                norm = F.instance_norm(x.transpose(1, 2), eps=1e-8).transpose(1, 2)
                expected = (norm.reshape(b, c, 8, 4)*gamma[:, :, None, :]
                            + beta[:, :, None, :]).reshape(b*c, 8, 4)
                torch.testing.assert_close(actual, expected)
                self.assertTrue(actual.is_contiguous())
                torch.testing.assert_close(actual.view(-1, 4), expected.reshape(-1, 4))
                actual.square().mean().backward()
                self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all()
                                    for v in (x, gamma, beta)))

    def test_batch_permutation(self):
        b, c = 3, 16
        x = torch.randn(b, c, 8, 4)
        gamma, beta = torch.randn(b, c, 4), torch.randn(b, c, 4)
        perm = torch.tensor([2, 0, 1])
        original = self.align(SimpleNamespace(num_channels=c), x.reshape(b*c, 8, 4),
                              gamma, beta, b, b*c, 8, 4).reshape(b, c, 8, 4)
        changed = self.align(SimpleNamespace(num_channels=c), x[perm].reshape(b*c, 8, 4),
                             gamma[perm], beta[perm], b, b*c, 8, 4).reshape(b, c, 8, 4)
        torch.testing.assert_close(changed, original[perm])

    def test_bad_shapes_are_rejected(self):
        x = torch.zeros(6, 8, 4)
        with self.assertRaises(ValueError):
            self.align(SimpleNamespace(num_channels=3), x, torch.ones(2, 3, 4),
                       torch.zeros(2, 3, 4), 2, 5, 8, 4)
        with self.assertRaises(ValueError):
            self.align(SimpleNamespace(num_channels=3), x, torch.ones(2, 3, 4),
                       torch.zeros(1, 3, 4), 2, 6, 8, 4)

    def test_actual_moe_forward_and_backward(self):
        # Import the real MoE modules without pulling in optional T5 dependencies.
        package_name = '_style_cpu_layers'
        package = ModuleType(package_name)
        package.__path__ = [str(ROOT/'MoE_moment/momentfm/models/layers')]
        sys.modules[package_name] = package
        module = importlib.import_module(package_name+'.SA_MoE')
        factory = module.SA_MoEFactory(d_model=16, d_ff=32, num_experts=5,
                                      dropout=0.0, expert_dim_ratio=1/8,
                                      routing_strategy='simple')
        moe = factory.create_module(layer_id=0, top_k=2, aux_loss_weight=1.0,
                                    enable_shared_backbone_hypernetwork=True,
                                    num_subjects=3, num_channels=16,
                                    subject_embedding_dim=8, expert_embedding_dim=4,
                                    hyper_expert_hidden_dim=8, moe_conditioning_dim=8)
        x = torch.randn(3, 16, 8, 16)
        sids = torch.tensor([1, 2, 3])
        perm = torch.tensor([2, 0, 1])
        moe.eval()
        with torch.no_grad():
            original = moe(x.reshape(48, 8, 16), subject_ids=sids).reshape(3, 16, 8, 16)
            changed = moe(x[perm].reshape(48, 8, 16), subject_ids=sids[perm]).reshape(3, 16, 8, 16)
        torch.testing.assert_close(changed, original[perm], atol=1e-5, rtol=1e-4)
        moe.train()
        output = moe(x.reshape(48, 8, 16), subject_ids=sids)
        self.assertEqual(tuple(output.shape), (48, 8, 16))
        loss = output.square().mean()+0.001*moe.get_aux_loss()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for group in (moe.subject_embedding, moe.shared_backbone_hypernetwork,
                      moe.shared_router, moe.shared_hyper_expert, factory.optimized_global_pool):
            gradients = [p.grad for p in group.parameters() if p.requires_grad and p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(g).all() for g in gradients))


class ConfigTests(unittest.TestCase):
    def test_forward_explicit_settings_without_checkpoint_mutation(self):
        seen = []
        class DummyModel:
            def __init__(self, config, decoupling_config):
                seen.append(config)
        class DummyPipeline:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
        fn = method('MoE_moment/momentfm/models/SS_MOMENT.py', 'SageStreamPipeline',
                    'from_pretrained', {'SageStream': DummyModel, 'torch': torch})
        # Temporarily supply only the namespace helper used by this method.
        import sys
        from types import ModuleType
        key = 'momentfm.utils.utils'
        previous = sys.modules.get(key)
        module = ModuleType(key)
        module.NamespaceWithDefaults = SimpleNamespace
        sys.modules[key] = module
        try:
            for nested in (False, True):
                with self.subTest(nested=nested):
                    config = {'seq_len': 512, 'n_channels': 1, 'task_name': 'reconstruction',
                              'add_positional_embedding': True}
                    if nested:
                        config['t5_config'] = {'d_model': 16}
                    reader = mock_open(read_data=json.dumps(config))
                    with patch.dict(fn.__func__.__globals__, {'open': reader}), patch('os.path.exists', return_value=False):
                        pipeline = fn.__func__(DummyPipeline, 'fake-checkpoint', model_kwargs={
                            'seq_len': 256, 'n_channels': 16, 'add_positional_embedding': False,
                            'task_name': 'classification', 'num_class': 5, 'freeze_head': False})
                    self.assertEqual(seen[-1].seq_len, 256)
                    self.assertEqual(seen[-1].n_channels, 16)
                    self.assertFalse(seen[-1].add_positional_embedding)
                    self.assertEqual(pipeline.kwargs['num_class'], 5)
                    self.assertFalse(pipeline.kwargs['freeze_head'])
                    reader.assert_called_once_with(str(Path('fake-checkpoint')/'config.json'), 'r')
        finally:
            if previous is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = previous


if __name__ == '__main__':
    unittest.main(verbosity=2)
