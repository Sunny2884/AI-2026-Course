"""Offline checks for the public command. No GPU, ZIP or model downloads."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from rgbd_seg.dpseg_inference import load_pair, required_weights
from tools import predict_dpseg as cli


class PortableInferenceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_no_training_archive_required_but_present_protocol_is_checked(self):
        manifest = cli.read(cli.DEFAULT_MANIFEST)
        for name in ('protocol', 'system_protocol'):
            manifest[name]['path'] = str(self.path / (name + '.json'))
        path = self.path / 'manifest.json'
        cli.write(path, manifest)
        _, config, receipt = cli.check_manifest(path)
        self.assertEqual(receipt['original_protocols_verified'], [])
        self.assertFalse(receipt['weights_verified'])
        self.assertEqual(config['test_count'], 2112)
        with self.assertRaises(FileNotFoundError):
            cli.check_manifest(path, verify_evidence=True)
        cli.write(self.path / 'protocol.json', {})
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            cli.check_manifest(path)

    def test_source_and_inference_configuration_checks(self):
        path = self.path / 'manifest.json'
        for field, key in [('inference', 'sha256'), ('source_sha256', 'rgbd_seg/dpseg_inference.py')]:
            manifest = cli.read(cli.DEFAULT_MANIFEST)
            manifest[field][key] = '0' * 64
            cli.write(path, manifest)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'SHA256'):
                cli.check_manifest(path)

    def test_stage_weights_and_order_hash(self):
        self.assertEqual(required_weights('S0'), ('rgb',))
        self.assertEqual(required_weights('S1'), ('base',))
        for stage in ('S2', 'S3', 'S4'):
            self.assertEqual(required_weights(stage), ('base', 'heads'))
        with self.assertRaises(ValueError):
            required_weights('all')
        self.assertNotEqual(cli.test_order_digest([1, 2]), cli.test_order_digest([2, 1]))

    def test_invalid_weight_does_not_fall_back_to_local_copy(self):
        data = self.path / 'checkpoint'
        data.write_bytes(b'weights')
        expected = hashlib.sha256(b'weights').hexdigest()
        published = self.path / 'checkpoint.safetensors'
        config = dict(weights=dict(base=dict(path=str(published), source_sha256=expected,
                                               sha256='0' * 64, bytes=1)))
        manifest = dict(weights=dict(base=dict(path=str(data), sha256=expected)))
        resolved = cli.verified_weights(manifest, config, 'S1')
        self.assertEqual(resolved['base']['format'], 'torch')
        published.write_bytes(b'bad')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            cli.verified_weights(manifest, config, 'S1')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            cli.verified_weights(manifest, config, 'S1', base=published)

    def test_decode_aligned_metric_depth_and_invalid_codes(self):
        rgb, depth = self.path / 'rgb.png', self.path / 'depth.png'
        Image.new('RGB', (1024, 1024), (255, 0, 0)).save(rgb)
        z = np.full((1024, 1024), 500, np.uint16)
        z[0, :2] = [0, 65535]
        Image.fromarray(z).save(depth)
        sample = load_pair(rgb, depth, .001, 65535, 'S4')
        self.assertEqual(set(sample), {'image', 'depth_m', 'depth_valid'})
        torch.testing.assert_close(sample['depth_m'][0, 0, :3], torch.tensor([0., 0., .5]))
        self.assertEqual(sample['depth_valid'][0, 0, :3].tolist(), [False, False, True])
        self.assertEqual(sample['image'][:, 0, 0].tolist(), [1., 0., 0.])
        self.assertEqual(load_pair(rgb, None, None, 0, 'S0').mode, 'RGB')
        for scale in (0, float('nan'), None):
            with self.assertRaises(ValueError):
                load_pair(rgb, depth, scale, 0, 'S1')
        Image.new('L', (1024, 1024)).save(depth)
        with self.assertRaisesRegex(ValueError, 'uint16'):
            load_pair(rgb, depth, .001, 0, 'S4')
        Image.new('RGB', (100, 100)).save(rgb)
        with self.assertRaisesRegex(ValueError, '1024'):
            load_pair(rgb, depth, .001, 0, 'S4')

    def test_pair_writer_and_non_overwrite_without_gpu(self):
        rgb = self.path / 'rgb.png'
        Image.new('RGB', (1024, 1024)).save(rgb)
        output = self.path / 'results'
        args = cli.parser().parse_args(['pair', '--stage', 'S0', '--rgb', str(rgb), '--output', str(output)])
        with patch.object(cli, 'verified_weights', return_value={}), \
                patch('rgbd_seg.dpseg_inference.configure_cuda'), \
                patch('torch.cuda.get_device_name', return_value='mock'), \
                patch('rgbd_seg.dpseg_inference.load_models', return_value=(None, None)), \
                patch('rgbd_seg.dpseg_inference.predict_stage', return_value=([], {})):
            cli.dataset(args)
            with self.assertRaises(FileExistsError):
                cli.dataset(args)
        receipt = cli.read(output / 'run.json')
        self.assertFalse(receipt['submission_ready'])
        self.assertEqual(receipt['stage'], 'S0')
        self.assertEqual(receipt['prediction_input_keys'], ['image'])
        self.assertEqual(json.loads((output / 'predictions.jsonl').read_text())['predictions'], [])


if __name__ == '__main__':
    unittest.main()
