"""Supervise the one-request-at-a-time native JSON Lines inference server."""
import json
import math
import os
import selectors
import subprocess
import threading
import time
import uuid
from pathlib import Path


class NativeInferenceService:
    def __init__(self, executable, artifacts, startup_timeout=300, timeout=1800):
        self.executable = str(executable)
        self.artifacts = str(artifacts)
        self.startup_timeout = startup_timeout
        self.timeout = timeout
        self.process = None
        self._buffer = bytearray()
        self._stderr_thread = None

    def _drain_stderr(self, pipe):
        try:
            for line in iter(pipe.readline, b""):
                print("Native inference: " + line.decode("utf-8", "replace").rstrip(), flush=True)
        except OSError:
            pass

    def stop(self):
        process = self.process
        self.process = None
        self._buffer.clear()
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe:
                pipe.close()
        if self._stderr_thread:
            self._stderr_thread.join(timeout=10)
            self._stderr_thread = None

    def _frame(self, timeout):
        deadline = time.monotonic() + timeout
        if self.process is None:
            raise BrokenPipeError("native child absent")
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while True:
                boundary = self._buffer.find(b"\n")
                if boundary >= 0:
                    frame = bytes(self._buffer[:boundary])
                    del self._buffer[:boundary + 1]
                    if len(frame) > 65536:
                        raise ValueError("native frame too large")
                    value = json.loads(frame)
                    if not isinstance(value, dict):
                        raise ValueError("native frame must be an object")
                    return value
                if len(self._buffer) > 65536:
                    raise ValueError("native frame too large")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("native response timed out")
                if not selector.select(remaining):
                    raise TimeoutError("native response timed out")
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk:
                    raise EOFError("native child exited")
                self._buffer.extend(chunk)

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.stop()
        self.process = subprocess.Popen(
            [self.executable, self.artifacts], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
            env={**os.environ, "SWIMMABLE_MMAP": "1"},
        )
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self.process.stderr,), daemon=True,
        )
        self._stderr_thread.start()
        try:
            ready = self._frame(self.startup_timeout)
            if ready != {"version": 1, "type": "ready", "runtime": "ncnn"}:
                raise RuntimeError("native readiness invalid")
        except Exception:
            self.stop()
            raise

    def predict(self, original, model_input, diagnostics):
        try:
            self.start()
            request_id = uuid.uuid4().hex
            request = {"version": 1, "type": "predict", "id": request_id,
                       "original": str(original), "model_input": str(model_input),
                       "diagnostics": str(diagnostics) if diagnostics is not None else None}
            frame = (json.dumps(request, separators=(",", ":")) + "\n").encode()
            if len(frame) > 65536:
                raise ValueError("native request too large")
            self.process.stdin.write(frame)
            response = self._frame(self.timeout)
            if response.get("version") != 1 or response.get("type") != "response" or response.get("id") != request_id:
                raise ValueError("native response ID or version invalid")
            state = response.get("state")
            result = response.get("result")
            if state == "ok":
                if not isinstance(result, dict) or set(result) != {"waviness", "preprocessing_seconds", "prediction_seconds"}:
                    raise ValueError("native result invalid")
                values = list(result.values())
                if any(type(value) not in (float, int) or not math.isfinite(value) for value in values):
                    raise ValueError("native numeric result invalid")
                if not 0 <= result["waviness"] <= 1 or result["preprocessing_seconds"] < 0 or result["prediction_seconds"] < 0:
                    raise ValueError("native numeric range invalid")
                return "ok", result
            if state in ("no_water", "inference_failed") and result is None:
                return state, None
            raise ValueError("native state invalid")
        except TimeoutError:
            self.stop()
            return "inference_timeout", None
        except (OSError, EOFError, BrokenPipeError, ValueError, json.JSONDecodeError):
            self.stop()
            return "inference_failed", None
