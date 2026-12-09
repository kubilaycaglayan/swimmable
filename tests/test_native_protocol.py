"""Native server protocol and supervisor recovery checks (requires built artifacts)."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from backend.native_inference_service import NativeInferenceService

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / '.private/native-build/swimmable-server'
MODELS = ROOT / '.private/native-conversion/pinned-001'
INVENTORY = ROOT / '.private/native-reference/inventory-001.json'


@unittest.skipUnless(SERVER.is_file() and MODELS.is_dir() and INVENTORY.is_file(), 'native build and private fixtures required')
class NativeProtocolTest(unittest.TestCase):
    def test_verified_readiness_and_repeated_prediction(self):
        photo = next(row for row in json.loads(INVENTORY.read_text())['photos'] if row['model_version'] == 'fast-v2.2:a1a8f655')
        with tempfile.TemporaryDirectory() as directory:
            service = NativeInferenceService(SERVER, MODELS, startup_timeout=10, timeout=10)
            try:
                for index in range(2):
                    state, result = service.predict(ROOT / photo['raw_local_path'], Path(directory) / f'{index}.jpg', None)
                    self.assertEqual(state, 'ok')
                    self.assertAlmostEqual(result['waviness'], float(photo['waviness']), places=5)
                self.assertEqual(service.process.poll(), None)
                service.process.kill()
                service.process.wait()
                state, result = service.predict(ROOT / photo['raw_local_path'], Path(directory) / 'restart.jpg', None)
                self.assertEqual(state, 'ok')
            finally:
                service.stop()

    def test_bad_artifact_fails_before_readiness(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / 'manifest.json').write_text((MODELS / 'manifest.json').read_text())
            process = subprocess.run([str(SERVER), str(path)], input='', text=True, capture_output=True, timeout=10)
            self.assertNotEqual(process.returncode, 0)
            self.assertEqual(process.stdout, '')

    def test_io_failures_do_not_poison_next_request(self):
        photo = next(row for row in json.loads(INVENTORY.read_text())['photos'] if row['model_version'] == 'fast-v2.2:a1a8f655')
        with tempfile.TemporaryDirectory() as directory:
            service = NativeInferenceService(SERVER, MODELS, startup_timeout=10, timeout=10)
            try:
                self.assertEqual(service.predict(Path(directory) / 'missing.jpg', Path(directory) / 'out.jpg', None), ('inference_failed', None))
                self.assertEqual(service.predict(ROOT / photo['raw_local_path'], Path(directory), None), ('inference_failed', None))
                state, result = service.predict(ROOT / photo['raw_local_path'], Path(directory) / 'good.jpg', None)
                self.assertEqual(state, 'ok')
                self.assertTrue(0 <= result['waviness'] <= 1)
            finally:
                service.stop()

    def test_malformed_request_closes_process(self):
        process = subprocess.Popen([str(SERVER), str(MODELS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            self.assertEqual(json.loads(process.stdout.readline())['type'], 'ready')
            process.stdin.write('{bad json}\n')
            process.stdin.flush()
            self.assertEqual(process.wait(timeout=10), 1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()
            process.stderr.close()


if __name__ == '__main__':
    unittest.main()
