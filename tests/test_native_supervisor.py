"""Supervisor behavior against deliberately broken native protocol peers."""
import os
import tempfile
import unittest
from pathlib import Path
from backend.native_inference_service import NativeInferenceService

READY = '{"version":1,"type":"ready","runtime":"ncnn"}'


class NativeSupervisorTest(unittest.TestCase):
    def fake(self, behavior):
        temporary = tempfile.TemporaryDirectory()
        script = Path(temporary.name) / 'server'
        script.write_text('#!/usr/bin/env python3\nimport json,sys,time\n'
                          f'print({READY!r},flush=True)\n'
                          'for line in sys.stdin:\n'
                          '  request=json.loads(line)\n'
                          f'  {behavior}\n')
        script.chmod(0o755)
        return temporary, NativeInferenceService(script, temporary.name, startup_timeout=1, timeout=.05)

    def test_wrong_id_fails_and_reaps_child(self):
        temporary, service = self.fake('print(json.dumps({"version":1,"type":"response","id":"wrong","state":"no_water","result":None}),flush=True)')
        try:
            state, result = service.predict('photo','out',None)
            self.assertEqual((state,result),('inference_failed',None))
            self.assertIsNone(service.process)
        finally:
            service.stop();temporary.cleanup()

    def test_timeout_fails_and_reaps_child(self):
        temporary, service = self.fake('time.sleep(1)')
        try:
            state, result = service.predict('photo','out',None)
            self.assertEqual((state,result),('inference_timeout',None))
            self.assertIsNone(service.process)
        finally:
            service.stop();temporary.cleanup()

    def test_invalid_number_fails(self):
        temporary, service = self.fake('print(json.dumps({"version":1,"type":"response","id":request["id"],"state":"ok","result":{"waviness":float("nan"),"preprocessing_seconds":1,"prediction_seconds":1}}),flush=True)')
        try:
            self.assertEqual(service.predict('photo','out',None),('inference_failed',None))
        finally:
            service.stop();temporary.cleanup()

    def test_child_exit_restarts_on_next_request(self):
        temporary, service = self.fake('print(json.dumps({"version":1,"type":"response","id":request["id"],"state":"no_water","result":None}),flush=True);sys.exit(0)')
        try:
            self.assertEqual(service.predict('photo','out',None),('no_water',None))
            service.process.wait(timeout=1)
            self.assertEqual(service.predict('photo','out',None),('no_water',None))
        finally:
            service.stop();temporary.cleanup()

    def test_malformed_json_fails_and_reaps_child(self):
        temporary, service = self.fake('print("not json",flush=True)')
        try:
            self.assertEqual(service.predict('photo','out',None),('inference_failed',None))
            self.assertIsNone(service.process)
        finally:
            service.stop();temporary.cleanup()

    def test_startup_exit_reaps_child(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / 'server'
            script.write_text('#!/usr/bin/env python3\nraise SystemExit(1)\n')
            script.chmod(0o755)
            service = NativeInferenceService(script, directory, startup_timeout=1)
            with self.assertRaises(EOFError):
                service.start()
            self.assertIsNone(service.process)


if __name__ == '__main__':
    unittest.main()
