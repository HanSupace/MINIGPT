import unittest

import torch

from models.baseline import ContextLanguageModel
from training.train_baseline import generate


class TestBaseline(unittest.TestCase):

    def test_logits_shape(self):

        model = ContextLanguageModel(
            vocab_size=10,
            embed_dim=4
        )

        x = torch.tensor([
            [1, 2, 3],
            [4, 5, 6]
        ])

        logits, _ = model(x)

        self.assertEqual(
            logits.shape,
            (2, 3, 10)
        )

    def test_causal(self):

        model = ContextLanguageModel(10, 4)

        x1 = torch.tensor([[1, 2, 3]])
        x2 = torch.tensor([[1, 2, 9]])

        logits1, _ = model(x1)
        logits2, _ = model(x2)

        torch.testing.assert_close(
            logits1[:, :2, :],
            logits2[:, :2, :]
        )

    def test_previous_token(self):

        model = ContextLanguageModel(4, 2)

        with torch.no_grad():

            model.token_embedding.weight.zero_()
            model.lm_head.weight.zero_()
            model.lm_head.bias.zero_()

            model.token_embedding.weight[1, 0] = 1

            model.lm_head.weight[0, 0] = 1

        x1 = torch.tensor([[0, 2]])
        x2 = torch.tensor([[1, 2]])

        logits1, _ = model(x1)
        logits2, _ = model(x2)

        self.assertNotEqual(
            logits1[0, -1, 0].item(),
            logits2[0, -1, 0].item()
        )

    def test_generation(self):

        model = ContextLanguageModel(10, 4)

        x = torch.tensor([[1, 2]])

        a = generate(
            model,
            x,
            max_new_tokens=5,
            seed=42
        )

        b = generate(
            model,
            x,
            max_new_tokens=5,
            seed=42
        )

        self.assertEqual(a.shape, (1, 7))

        self.assertTrue(torch.equal(a, b))

        self.assertGreaterEqual(a.min().item(), 0)
        self.assertLess(a.max().item(), 10)


if __name__ == "__main__":
    unittest.main()