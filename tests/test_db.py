import unittest
from contextlib import contextmanager
from unittest.mock import patch
import psycopg
from backend import db


class WaitForDbTests(unittest.TestCase):
    def test_succeeds_without_retry_when_ready(self):
        attempts = 0

        class FakeConn:
            def execute(self, sql):
                self.sql = sql

        @contextmanager
        def fake_connection():
            nonlocal attempts
            attempts += 1
            yield FakeConn()

        with patch.object(db, "connection", fake_connection), patch.object(db.time, "sleep") as sleep_mock:
            db.wait_for_db(timeout=5.0, interval=0.5)

        self.assertEqual(attempts, 1)
        sleep_mock.assert_not_called()

    def test_retries_transient_operational_error_then_succeeds(self):
        attempts = 0

        class FakeConn:
            def execute(self, sql):
                pass

        @contextmanager
        def fake_connection():
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise psycopg.OperationalError("FATAL: the database system is starting up")
            yield FakeConn()

        clock = iter([0.0, 0.1, 0.6])
        with (
            patch.object(db, "connection", fake_connection),
            patch.object(db.time, "monotonic", side_effect=lambda: next(clock)),
            patch.object(db.time, "sleep") as sleep_mock,
        ):
            db.wait_for_db(timeout=5.0, interval=0.5)

        self.assertEqual(attempts, 3)
        self.assertEqual(sleep_mock.call_count, 2)

    def test_reraises_operational_error_after_timeout(self):
        @contextmanager
        def failing_connection():
            raise psycopg.OperationalError("connection refused")
            yield  # pragma: no cover

        clock = iter([0.0, 0.5, 1.0])
        with (
            patch.object(db, "connection", failing_connection),
            patch.object(db.time, "monotonic", side_effect=lambda: next(clock)),
            patch.object(db.time, "sleep") as sleep_mock,
        ):
            with self.assertRaises(psycopg.OperationalError):
                db.wait_for_db(timeout=1.0, interval=0.5)

        sleep_mock.assert_called_once_with(0.5)

    def test_does_not_retry_non_operational_errors(self):
        @contextmanager
        def broken_connection():
            raise ValueError("bad config")
            yield  # pragma: no cover

        with patch.object(db, "connection", broken_connection), patch.object(db.time, "sleep") as sleep_mock:
            with self.assertRaises(ValueError):
                db.wait_for_db(timeout=5.0, interval=0.5)

        sleep_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
