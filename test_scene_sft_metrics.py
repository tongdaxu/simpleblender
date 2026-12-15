import unittest
import torch
import torch.nn.functional as F
from scene_sft_metrics import code_mask, token_stats


class TestSceneSftMetrics(unittest.TestCase):
    def test_mask(self):
        labels = torch.tensor([
            [-100, 1, 4, 2, 5, 6],  # complete thinking
            [-100, -100, 4, 2, 5, 6],  # opening marker masked
            [-100, -100, 5, 6, 7, -100],  # code only
            [-100, 1, 4, 5, -100, -100],  # truncated thinking
        ])
        self.assertEqual(code_mask(labels, 2, 1).tolist(), [
            [False, False, False, False, True, True],
            [False, False, False, False, True, True],
            [False, False, True, True, True, False],
            [False] * 6,
        ])

    def test_shift_and_nll(self):
        torch.manual_seed(0)
        labels = torch.tensor([[-100, 1, 4, 2, 5, 6], [-100, 5, 6, -100, -100, -100]])
        logits = torch.randn(2, 6, 10)
        stats = token_stats(logits, labels, 2, 1, chunk_size=2)
        y = labels[:, 1:]
        scores = logits[:, :-1]
        valid = y != -100
        code = code_mask(labels, 2, 1)[:, 1:]
        for offset, mask in [(0, valid), (3, code)]:
            self.assertAlmostEqual(stats[offset].item(), F.cross_entropy(scores[mask], y[mask], reduction='sum').item(), places=5)
            self.assertEqual(stats[offset+1].item(), (scores.argmax(-1)[mask] == y[mask]).sum().item())
            self.assertEqual(stats[offset+2].item(), mask.sum().item())


if __name__ == '__main__':
    unittest.main()
