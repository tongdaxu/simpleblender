import unittest
import torch
import torch.nn.functional as F
from scene_sft_metrics import code_mask, token_stats, sequence_starts, segmented_code_mask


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

    def test_packed_equivalence(self):
        torch.manual_seed(2)
        labels = torch.tensor([[-100, 1, 4, 2, 5, 6],
                               [-100, 1, 7, 2, 8, 9],
                               [-100, 5, 6, 7, 8, 9]])
        logits = torch.randn(3, 6, 10)
        expected = token_stats(logits, labels, 2, 1)
        flat = labels.reshape(1, -1)
        pos = torch.arange(6).repeat(3).unsqueeze(0)
        for inputs in ({'text_position_ids': pos},
                       {'position_ids': pos},
                       {'position_ids': pos.unsqueeze(0).expand(4, -1, -1)},
                       {'cu_seq_lens_q': torch.tensor([0, 6, 12, 18])}):
            starts = sequence_starts(flat, inputs, True)
            actual = token_stats(logits.reshape(1, 18, 10), flat, 2, 1, starts=starts)
            torch.testing.assert_close(actual, expected)

    def test_boundary_shift_and_unclosed(self):
        labels = torch.tensor([[-100, 1, 4, 2, 5, 6, 1, 7, 8]])
        starts = sequence_starts(labels, {'cu_seqlens_q': [0, 6, 9]}, True)
        self.assertEqual(segmented_code_mask(labels, 2, 1, starts).tolist(),
                         [[False, False, False, False, True, True, False, False, False]])
        stats = token_stats(torch.randn(1, 9, 10), labels, 2, 1, starts=starts)
        self.assertEqual(stats[2].item(), 7)
        self.assertEqual(stats[5].item(), 2)

    def test_masked_delimiters(self):
        labels = torch.tensor([[-100, -100, 4, -100, 5, 6, -100, -100, 7, 8]])
        ids = torch.tensor([[0, 1, 4, 2, 5, 6, 0, 1, 7, 8]])
        starts = sequence_starts(labels, {'cu_seq_lens_q': [0, 6, 10]}, True)
        self.assertEqual(segmented_code_mask(labels, 2, 1, starts, ids).tolist(),
                         [[False, False, False, False, True, True, False, False, False, False]])

    def test_reject_ambiguous_boundaries(self):
        labels = torch.zeros(1, 8, dtype=torch.long)
        for inputs in ({}, {'position_ids': torch.zeros(3, 1, 8)},
                       {'cu_seq_lens_q': [0, 4, 7]},
                       {'position_ids': torch.tensor([[0, 1, 2, 2, 3, 4, 5, 6]])}):
            with self.assertRaises(RuntimeError):
                sequence_starts(labels, inputs, True)


if __name__ == '__main__':
    unittest.main()
