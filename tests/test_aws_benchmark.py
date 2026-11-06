import base64
import gzip
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('decode_benchmark_console',ROOT/'scripts/aws/decode_benchmark_console.py')
module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class AwsBenchmarkTests(unittest.TestCase):
    def test_console_decoder_rejects_cpu_result(self):
        payload = base64.b64encode(gzip.compress(json.dumps({'status':'success','device':'cpu'}).encode())).decode()
        with self.assertRaises(ValueError): module.decode('ENCORE_RESULT_BEGIN\n'+payload+'\nENCORE_RESULT_END')

    def test_console_decoder_handles_wrapped_payload(self):
        expected = {'status':'success','device':'cuda','gpu_name':'test'}
        payload = base64.b64encode(gzip.compress(json.dumps(expected).encode())).decode()
        wrapped = '\n'.join(payload[i:i+20] for i in range(0,len(payload),20))
        self.assertEqual(module.decode('boot log\nENCORE_RESULT_BEGIN\n'+wrapped+'\nENCORE_RESULT_END\nfinished'),expected)

    def test_prepared_bundle_has_no_labels_and_fits_ec2_limit(self):
        folder = ROOT/'output/aws_mert_benchmark'
        if not folder.exists(): self.skipTest('Run build_benchmark_bundle.py first')
        manifest = json.loads((folder/'manifest.json').read_text())
        self.assertFalse(manifest['label_fields_included'])
        self.assertEqual(len(manifest['tracks']),12)
        for track in manifest['tracks']:
            self.assertEqual(set(track),{'track_id','preview_url','audio_sha256'})
        script = (folder/'user_data.sh').read_text()
        self.assertLessEqual(len(script.encode()),16384)
        self.assertIn('--on-active=2h',script)
        self.assertIn('shutdown -h +1',script)
        self.assertIn('--device cuda',script)


if __name__ == '__main__': unittest.main()
