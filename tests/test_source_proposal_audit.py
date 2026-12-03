import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from src.config import load_config, validate_config
from src.data.source_audit import reconcile, rebase_selection, source_identifiers
from src.evaluation.input_audit import audit_identity
from src.evaluation.proposal_input_audit import difference, review_packet
from src.perturbations.transforms import apply_condition, validate_condition
from src.utils import digest, image_digest, read_json


ROOT = Path(__file__).resolve().parents[1]


class SourceAuditTests(unittest.TestCase):
    def test_identifier_variants_and_aliases(self):
        aliases = read_json(ROOT / 'configs/sources/microvqa-aliases-v1.json')['aliases']
        variants = ['https://www.nature.com/articles/s41586-024-07112-w.pdf',
                    'https://www.nature.com/articles/s41586-024-07112-w/figures/3',
                    'https://doi.org/10.1038/s41586-024-07112-w?x=2',
                    'https://pmc.ncbi.nlm.nih.gov/articles/PMC10972748/']
        for value in variants:
            self.assertEqual(source_identifiers(value, aliases), (['doi:10.1038/s41586-024-07112-w'], 'paper_identifier'))
        self.assertEqual(source_identifiers('https://www.biorxiv.org/content/10.1101/2024.01.02.123456v2.full.pdf', {})[0],
                         ['doi:10.1101/2024.01.02.123456'])
        self.assertEqual(source_identifiers('Question writer owns this image', {})[0], [])
        self.assertEqual(source_identifiers('HPA license', {})[1], 'atlas_without_verified_specimen_identity')

    def fixture(self):
        sources = ['10.1038/paper-a', '10.1038/paper-a', '10.1038/paper-b',
                   '10.1038/paper-c', 'Question writer owns this image', 'Question writer owns this image']
        records = [{'sample_id': str(i), 'images_source': source, 'contributor_id': 'same-person'} for i, source in enumerate(sources)]
        # Image edge 1--2 joins a second paper to the dev component transitively.
        split = {'data_sha256': 'd', 'group_assignments': {str(i): str(1 if i == 2 else i) for i in range(6)},
                 'partitions': {'dev': {'sample_ids': ['0']}, 'test': {'sample_ids': ['1', '2', '3', '4', '5']}}}
        split['split_id'] = digest(split)
        return records, split

    def test_transitive_source_leakage_quarantine_and_no_license_merge(self):
        rows, old = self.fixture()
        report, split = reconcile(rows, old, {})
        self.assertEqual(split['partitions']['dev']['sample_ids'], ['0'])
        self.assertEqual(split['partitions']['test']['sample_ids'], ['3'])
        self.assertEqual(split['partitions']['excluded']['sample_ids'], ['1', '2', '4', '5'])
        self.assertEqual(split['group_assignments']['0'], split['group_assignments']['2'])
        self.assertNotEqual(split['group_assignments']['4'], split['group_assignments']['5'])
        self.assertEqual(split['validation']['dev_test_source_group_overlap'], 0)
        self.assertEqual((report, split), reconcile(list(reversed(rows)), old, {}))
        with self.assertRaises(ValueError):
            reconcile(rows[:-1] + [rows[0]], old, {})
        old['data_sha256'] = 'corrupted'
        with self.assertRaisesRegex(ValueError, 'historical split'):
            reconcile(rows, old, {})

    def test_rebased_pilot_keeps_exact_ids_and_sealed_split(self):
        old = read_json(ROOT / 'configs/samples/pilot50-v1.json')
        split = read_json(ROOT / 'configs/splits/microvqa-source-v1.json')
        result = rebase_selection(old, split)
        self.assertEqual(result, read_json(ROOT / 'configs/samples/proposal50-v1.json'))
        self.assertEqual(result['sample_ids'], old['sample_ids'])
        self.assertEqual(result['summary']['n_groups'], 41)
        self.assertEqual(split['split_id'], digest({k: v for k, v in split.items() if k != 'split_id'}))


class ProposalInputTests(unittest.TestCase):
    def test_bicubic_both_directions_and_legacy_unchanged(self):
        images = [Image.fromarray(np.random.default_rng(i).integers(0, 256, (51, 73, 3), dtype=np.uint8)) for i in range(2)]
        hashes = [image_digest(im) for im in images]
        proposal = {'kind': 'resolution', 'scale': 0.5, 'downsample_resample': 'bicubic', 'upsample_resample': 'bicubic'}
        actual, info = apply_condition(images, (), proposal, 42)
        self.assertEqual(info['downsampled_sizes'], [(36, 26)] * 2)
        for source, result in zip(images, actual):
            expected = source.resize((36, 26), Image.Resampling.BICUBIC).resize(source.size, Image.Resampling.BICUBIC)
            self.assertEqual(image_digest(result), image_digest(expected))
        legacy, metadata = apply_condition(images, (), {'kind': 'resolution', 'scale': 0.5}, 42)
        for source, result in zip(images, legacy):
            expected = source.resize((36, 26), Image.Resampling.LANCZOS).resize(source.size, Image.Resampling.BICUBIC)
            self.assertEqual(image_digest(result), image_digest(expected))
        self.assertNotIn('downsample_resample', metadata)
        self.assertEqual(hashes, [image_digest(im) for im in images])
        with self.assertRaises(ValueError):
            validate_condition({**proposal, 'downsample_resample': 'invented'})

    def test_native_size_blur_and_config_identity(self):
        config = load_config(ROOT / 'configs/experiments/proposal_inputs.json')
        validate_config(config)
        self.assertNotIn('study_preprocessing', config)
        images = (Image.new('RGB', (512, 1024)), Image.new('RGB', (2048, 1024)))
        for condition, expected in zip(config['conditions'][2:4], ([1, 2], [3, 6])):
            result, metadata = apply_condition(images, (), condition, 42)
            self.assertEqual(metadata['radii'], expected)
            self.assertEqual([im.size for im in result], [im.size for im in images])
        selection = read_json(ROOT / 'configs/samples/proposal50-v1.json')
        identity = audit_identity(config, selection)
        self.assertEqual(identity['schema'], 'input-audit-2')
        changed = copy.deepcopy(config)
        changed['conditions'][4]['scale'] = 0.3
        self.assertNotEqual(identity, audit_identity(changed, selection))

    def test_difference_constant_and_shape_failure(self):
        zeros = np.zeros((3, 4, 3))
        self.assertEqual(difference(zeros, zeros)['rgb_mae_0_1'], 0)
        self.assertIsNone(difference(zeros, zeros)['gradient_ratio'])
        self.assertFalse(difference(zeros, zeros)['rounded_rgb_changed'])
        with self.assertRaises(ValueError):
            difference(zeros, np.zeros((4, 3, 3)))

    def test_blinded_packet_omits_labels_and_never_marks_human_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = {}
            for name in ('baseline', 'blur_weak', 'blur_strong', 'resolution_weak', 'resolution_strong'):
                Image.new('RGB', (32, 32)).save(root / f'{name}.png')
                paths[name] = f'{name}.png'
            report = review_packet(root, [SimpleNamespace(sample_id='private-question', metadata={'key_image': 'source'})],
                                   {'private-question': [paths]}, 42)
            self.assertEqual(report['status'], 'pending')
            self.assertEqual(report['n_completed_reviews'], 0)
            body = (root / 'review/index.html').read_text(encoding='utf-8')
            for hidden in ('private-question', 'blur_weak', 'resolution_strong', 'review-answer-key'):
                self.assertNotIn(hidden, body)
            self.assertEqual(len(read_json(root / 'review-answer-key.json')['items']), 2)


if __name__ == '__main__':
    unittest.main()
