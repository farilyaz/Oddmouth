from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oddmouth.data import research_split  # noqa: E402


class SplitTest(unittest.TestCase):
    def test_test_set_is_separate_and_duplicate_texts_leave_training(self):
        train = [{'id': i, 'text': f'line {i}'} for i in range(100)]
        train[3]['text'] = 'Held  OUT'
        train[4]['text'] = 'line 85'
        out = research_split({'train': train, 'eval': [{'id': 'e', 'text': 'held out'}]}, 10, 5)
        self.assertEqual([x['id'] for x in out['test']], list(range(85, 95)))
        self.assertEqual([x['id'] for x in out['train']], [i for i in range(80) if i not in (3, 4)])


if __name__ == '__main__':
    unittest.main()
