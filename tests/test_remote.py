import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.remote import RangeReader  # noqa: E402

DATA = bytes(range(256)) * 10


class RangeReaderTest(unittest.TestCase):
    def test_reads_survive_stalls_and_short_replies(self):
        calls, waits = [], []

        def fetch(start, end):
            calls.append((start, end))
            if len(calls) == 2:
                raise TimeoutError
            return DATA[start:end - 1] if len(calls) == 4 else DATA[start:end]

        reader = RangeReader(fetch, len(DATA), piece=500, wait=waits.append)
        self.assertEqual(reader.read(), DATA)
        self.assertEqual(len(waits), 2)
        self.assertTrue(all(end - start <= 500 for start, end in calls))
        reader.seek(-10, io.SEEK_END)
        self.assertEqual(reader.read(100), DATA[-10:])

    def test_gives_up_after_the_last_attempt(self):
        def fetch(start, end):
            raise TimeoutError

        with self.assertRaises(TimeoutError):
            RangeReader(fetch, 10, attempts=3, wait=lambda s: None).read()


if __name__ == '__main__':
    unittest.main()
