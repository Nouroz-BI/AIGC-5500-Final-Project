'''Exercise adaptation models, frozen-parameter guarantees, caching and exports on CPU fixtures.'''

# Import required libraries
from contextlib import redirect_stdout
import io
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

from src.adaptation import (
    create_study, default_protocol, export_adaptation_results, load_adaptation_checkpoint,
    run_adaptation_model, run_comparisons, run_sanity_checks, run_tuning,
    select_configurations, validate_protocol, condition_specifications,
    make_checkpoint_bundle, interpretation_markdown,
)
from src.adaptation_plots import plot_history, plot_seed_metric, plot_textile_intervals
from src.adaptation_models import (
    CONDITIONS, IMAGENET_MEAN, IMAGENET_STD, LowRankConv2d, build_adapted_model,
    check_condition, merge_low_rank_adapters, parameter_groups, parameter_summary,
)
from src.config import CLASS_NAMES
from src.data import add_contrast_groups, assign_splits, audit_images
from src.image_data import fit_normalization, RealWasteDataset
from src.preparation import export_prepared, object_sha256


def fake_imagenet_state():
    '''A random ResNet-18 state stands in for the download in offline tests.'''

    torch.manual_seed(123)
    return resnet18(weights = None).state_dict()


class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = Path(__file__).resolve().parents[1]
        shutil.copytree(self.project / 'src', self.root / 'src',
                        ignore = shutil.ignore_patterns('__pycache__'))
        self.images = self.root / 'data' / 'raw' / 'realwaste-main' / 'RealWaste'
        colors = [(210, 30, 30), (30, 210, 30), (30, 30, 210), (210, 210, 30),
                  (210, 30, 210), (30, 210, 210), (150, 80, 20), (80, 20, 150), (20, 150, 80)]
        for label, name in enumerate(CLASS_NAMES):
            folder = self.images / name
            folder.mkdir(parents = True)
            for index in range(10):
                pixels = np.random.RandomState(label * 100 + index).randint(
                    0, 10, (12, 12, 3), dtype = np.uint8,
                ) + np.array(colors[label], dtype = np.uint8)
                pixels[index % 12, label % 12] = index + label
                Image.fromarray(pixels).save(folder / f'{index:02}.png')
        rows = add_contrast_groups(assign_splits(audit_images(self.images, 64)))
        metadata = {
            'image_size': 64, 'normalization': fit_normalization(rows, self.images, 64),
            'source': {'archive_sha256': 'constructed-fixture-only'},
            'config_sha256': object_sha256({'fixture': True}),
            'resolution_decision': {'selected_size': 64, 'evidence_path': 'fixture-only.json'},
            'duplicate_audit': {
                'policy': 'exact_pixels_and_confirmed_visual_v1', 'policy_applied': True,
                'exhaustive_visual_review': False, 'reviewed_pairs': 0, 'candidate_pairs': 0,
            },
        }
        self.prepared = export_prepared(rows, self.root / 'data' / 'processed' / 'realwaste',
                                        metadata)
        self.normalization = self.prepared.metadata['normalization']
        self.datasets = {
            split: RealWasteDataset(self.prepared.split(split), self.images, 64,
                                    self.normalization)
            for split in ('train', 'holdout', 'val')
        }
        self.protocol = default_protocol()
        self.protocol.update(purpose = 'constructed_smoke_only', epochs = 1, batch_size = 18)
        self.pretrained = fake_imagenet_state()
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.study = create_study(self.root, self.prepared, self.datasets, 'cpu',
                                  self.pretrained, self.protocol)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)
        self.temporary.cleanup()

    def model(self, condition):
        state = None if condition == 'random_init_control' else self.pretrained
        return build_adapted_model(condition, self.normalization, state)

    def test_official_protocol_cannot_be_shortened(self):
        changed = default_protocol()
        changed['epochs'] = 1
        with self.assertRaisesRegex(ValueError, 'frozen protocol'):
            validate_protocol(changed)
        validate_protocol(self.protocol)

    def test_trainable_sets_match_each_condition(self):
        counts = {}
        for condition in CONDITIONS:
            model = self.model(condition)
            self.assertTrue(check_condition(model))
            counts[condition] = parameter_summary(model)
        self.assertEqual(counts['head_only']['trainable_parameters'], 512 * 9 + 9)
        self.assertEqual(counts['full_depth_dependent']['trainable_parameters'],
                         counts['full_depth_dependent']['total_parameters'])
        self.assertEqual(counts['random_init_control']['total_parameters'], 11181129)
        lora = counts['low_rank_adapters']
        self.assertEqual(lora['trainable_parameters'], lora['adapter_parameters'] + 512 * 9 + 9)
        self.assertGreater(lora['adapter_parameters'], 0)

    def test_pretrained_weights_are_loaded_and_control_differs(self):
        pretrained = self.model('head_only').backbone.layer1[0].conv1.weight
        self.assertTrue(torch.equal(pretrained, self.pretrained['layer1.0.conv1.weight']))
        torch.manual_seed(5)
        control = self.model('random_init_control').backbone.layer1[0].conv1.weight
        self.assertFalse(torch.equal(control, self.pretrained['layer1.0.conv1.weight']))
        with self.assertRaises(ValueError):
            build_adapted_model('head_only', self.normalization, None)
        with self.assertRaises(ValueError):
            build_adapted_model('random_init_control', self.normalization, self.pretrained)

    def test_renormalizer_equals_direct_imagenet_normalization(self):
        pixels = torch.rand(2, 3, 8, 8)
        mean = torch.tensor(self.normalization['mean'])[None, :, None, None]
        std = torch.tensor(self.normalization['std'])[None, :, None, None]
        team = (pixels - mean) / std
        expected = (pixels - torch.tensor(IMAGENET_MEAN)[None, :, None, None]) \
            / torch.tensor(IMAGENET_STD)[None, :, None, None]
        converted = self.model('head_only').renormalize(team)
        self.assertTrue(torch.allclose(converted, expected, atol = 1e-5))

    def test_adapter_starts_equal_to_base_and_merge_is_exact(self):
        model = self.model('low_rank_adapters').eval()
        reference = self.model('head_only').eval()
        reference.backbone.fc.load_state_dict(model.backbone.fc.state_dict())
        images = torch.randn(3, 3, 64, 64)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(model(images), reference(images), atol = 1e-5))

        # Give every adapter nonzero output, then fold it into plain convolutions
        torch.manual_seed(1)
        for module in model.modules():
            if isinstance(module, LowRankConv2d):
                torch.nn.init.normal_(module.up.weight, std = 0.05)
        merged = merge_low_rank_adapters(model)
        self.assertFalse(any(isinstance(m, LowRankConv2d) for m in merged.modules()))
        with torch.inference_mode():
            self.assertTrue(torch.allclose(model(images), merged(images), atol = 1e-4))

    def test_depth_dependent_multipliers_shrink_toward_the_stem(self):
        groups = {g['name']: g['lr_multiplier']
                  for g in parameter_groups(self.model('full_depth_dependent'), 0.5)}
        self.assertEqual(groups, {
            'stem': 0.5 ** 5, 'layer1': 0.5 ** 4, 'layer2': 0.5 ** 3,
            'layer3': 0.5 ** 2, 'layer4': 0.5, 'head': 1.0,
        })
        for condition in ('head_only', 'low_rank_adapters', 'random_init_control'):
            multipliers = {g['lr_multiplier'] for g in parameter_groups(self.model(condition))}
            self.assertEqual(multipliers, {1.0})

    def test_frozen_batchnorm_stays_in_eval_mode(self):
        model = self.model('head_only')
        model.train()
        bn = model.backbone.bn1
        self.assertFalse(bn.training)
        self.assertTrue(model.backbone.fc.training)
        full = self.model('full_depth_dependent')
        full.train()
        self.assertTrue(full.backbone.bn1.training)

    def test_specifications_report_merged_deployable_size(self):
        table = condition_specifications(self.study).set_index('condition')
        self.assertLessEqual(table.loc['low_rank_adapters', 'deployable_state_mb'],
                             table.loc['low_rank_adapters', 'serialized_state_mb'])
        self.assertAlmostEqual(table.loc['head_only', 'deployable_state_mb'],
                               table.loc['head_only', 'serialized_state_mb'])

    def test_sanity_checks_pass_for_every_condition(self):
        with redirect_stdout(io.StringIO()):
            table = run_sanity_checks(self.study, steps = 120)
        self.assertEqual(table['condition'].tolist(), list(CONDITIONS))
        self.assertTrue(table['frozen_unchanged'].all())
        self.assertTrue(table['trainable_updated'].all())

    def test_run_freezes_parameters_caches_and_checkpoint_reloads(self):
        with redirect_stdout(io.StringIO()):
            run = run_adaptation_model(self.study, 'low_rank_adapters', 0, 0.001)
        self.assertTrue(run.record['frozen_state_unchanged'])
        saved = torch.load(self.root / run.record['checkpoint_path'], weights_only = True)
        for name, value in saved['state_dict'].items():
            if name.startswith('backbone.layer1.0.conv1.base'):
                key = name.replace('.base', '')
                self.assertTrue(torch.equal(value, self.pretrained[key.removeprefix('backbone.')]))
        model, payload = load_adaptation_checkpoint(
            self.root / run.record['checkpoint_path'], run.record['checkpoint_sha256'],
        )
        self.assertEqual(payload['config']['method'], 'low_rank_adapters')
        merged, _ = load_adaptation_checkpoint(
            self.root / run.record['checkpoint_path'], run.record['checkpoint_sha256'],
            merge = True,
        )
        images = torch.randn(2, 3, 64, 64)
        with torch.inference_mode():
            self.assertTrue(torch.allclose(model(images), merged(images), atol = 1e-4))
        with patch('src.adaptation.train_adaptation', side_effect = AssertionError('retrained')):
            with redirect_stdout(io.StringIO()):
                cached = run_adaptation_model(self.study, 'low_rank_adapters', 0, 0.001)
        self.assertTrue(cached.reused)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_adaptation_checkpoint(self.root / run.record['checkpoint_path'], '0' * 64)

    def test_missing_checkpoint_is_rejected_without_retraining(self):
        with redirect_stdout(io.StringIO()):
            run = run_adaptation_model(self.study, 'head_only', 0, 0.001)
        (self.root / run.record['checkpoint_path']).unlink()
        with patch('src.adaptation.train_adaptation', side_effect = AssertionError('retrained')):
            with self.assertRaisesRegex(ValueError, 'Missing or changed artifact'):
                run_adaptation_model(self.study, 'head_only', 0, 0.001)

    def test_changed_pretrained_weights_change_the_study_identity(self):
        other = {k: v.clone() for k, v in self.pretrained.items()}
        other['conv1.weight'][0, 0, 0, 0] += 1.0
        other_study = create_study(self.root, self.prepared, self.datasets, 'cpu',
                                   other, self.protocol)
        self.assertNotEqual(other_study.folder, self.study.folder)

    def test_full_pipeline_exports_sixteen_fits_and_twelve_final_runs(self):
        with redirect_stdout(io.StringIO()):
            trials = run_tuning(self.study)
            selected = select_configurations(trials)
            runs = run_comparisons(self.study, selected)
            tables = export_adaptation_results(self.study, runs, selected)
            bundle = make_checkpoint_bundle(self.study, runs)
        self.assertEqual(len(trials), 8)
        self.assertEqual(len(runs), 12)
        self.assertEqual(sum(not run.reused for run in runs), 8)
        self.assertEqual(len(tables['per_seed_metrics']), 12)
        self.assertEqual(len(tables['paired_vs_random_init']), 9)
        self.assertTrue((self.study.folder / 'completion.json').exists())
        self.assertIn('trainable_parameters', tables['per_seed_metrics'].columns)
        registry = tables['checkpoint_registry']
        self.assertEqual(len(registry), 12)
        for row in registry.to_dict('records'):
            self.assertTrue((self.root / row['holdout_predictions']).exists())
        self.assertTrue(bundle.exists())

        # Figures and text are generated from saved evidence only
        per_seed = tables['per_seed_metrics']
        for figure in (
            plot_history(runs, 'val_macro_f1', 'F1', 'F1'),
            plot_seed_metric(per_seed, 'macro_f1', 'F1', 'F1'),
            plot_textile_intervals(per_seed),
        ):
            self.assertTrue(figure.axes)
        text = interpretation_markdown(self.study, tables, None)
        self.assertIn('Test was not evaluated', text)
        self.assertIn('random_init_control', text)


if __name__ == '__main__':
    unittest.main()
