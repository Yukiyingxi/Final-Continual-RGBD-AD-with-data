"""Run from method/code with python -m unittest test_taylor_channels."""

import unittest

import torch
from torch import nn

from models.vision_transformer import Block
from optimizers import StableAdamW
from taylor_channels import BLOCKS, TaylorScores, channel_mask, compact_decoder


class TaylorChannelsTest(unittest.TestCase):
    def test_topk(self):
        score = torch.tensor([0.4, 0.9, 0.4, 0.1])
        self.assertEqual(channel_mask(score, 2).tolist(), [True, True, False, False])
        with self.assertRaises(ValueError):
            channel_mask(torch.zeros(4), 2)

    def test_scoring_compaction_and_next_step(self):
        torch.manual_seed(3)
        decoder = nn.ModuleList([Block(dim=8, num_heads=2) for _ in range(8)])
        params = list(decoder.parameters())
        opt = StableAdamW(params, lr=0.001)
        x = torch.randn(2, 5, 8)
        scorer = TaylorScores(decoder)
        # With loss=sum(fc2(h)), each row receives the column sums of fc2.weight.
        first = decoder[1].mlp
        h = first.act(first.fc1(x)).detach()
        expected = (h * first.fc2.weight.detach().sum(0)).abs().mean((0, 1))
        sum(block.mlp(x).sum() for block in decoder).backward()
        scores, masks = scorer.finish(24)
        torch.testing.assert_close(scores[1], expected)
        self.assertEqual(set(masks), set(BLOCKS))
        opt.step()
        opt.zero_grad(set_to_none=True)
        old = first.fc2.weight
        moment = opt.state[old]["exp_avg"][:, masks[1]].clone()
        with torch.no_grad():
            masked = [b.mlp.fc2(b.mlp.act(b.mlp.fc1(x)) * masks.get(i, 1))
                      for i, b in enumerate(decoder)]
        compact_decoder(decoder, masks, opt, params)
        for i, block in enumerate(decoder):
            self.assertEqual(block.mlp.fc1.out_features, 24 if i in BLOCKS else 32)
            torch.testing.assert_close(block.mlp(x), masked[i])
        self.assertEqual(set(params), set(decoder.parameters()))
        self.assertEqual(set(params), set(opt.param_groups[0]["params"]))
        self.assertNotIn(old, opt.state)
        torch.testing.assert_close(opt.state[first.fc2.weight]["exp_avg"], moment)
        before = first.fc2.weight.detach().clone()
        sum(block.mlp(x).square().mean() for block in decoder).backward()
        opt.step()
        self.assertEqual(opt.state[first.fc2.weight]["step"], 2)
        self.assertFalse(torch.equal(first.fc2.weight, before))


if __name__ == "__main__":
    unittest.main()
