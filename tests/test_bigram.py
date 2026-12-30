import unittest

import torch

from models.bigram import BigramLanguageModel
from training.train_bigram import make_windows


class TestBigram(unittest.TestCase):

    def test_shift(self):

        x, y = make_windows(
            [[0, 1, 2, 3]],
            block_size=3
        )

        self.assertEqual(
            x.tolist(),
            [[0, 1, 2]]
        )

        self.assertEqual(
            y.tolist(),
            [[1, 2, 3]]
        )

    def test_document_boundary(self):

        x, y = make_windows(
            [
                [1, 2, 3],
                [4, 5, 6]
            ],
            block_size=2
        )

        self.assertEqual(
            x.tolist(),
            [[1, 2], [4, 5]]
        )

        self.assertEqual(
            y.tolist(),
            [[2, 3], [5, 6]]
        )

    def test_logits_shape(self):

        model = BigramLanguageModel(10)

        x = torch.tensor([
            [1, 2, 3],
            [4, 5, 6]
        ])

        logits, loss = model(x)

        self.assertEqual(
            logits.shape,
            (2, 3, 10)
        )

        self.assertIsNone(loss)

    def test_embedding_lookup(self):

        model = BigramLanguageModel(4)

        with torch.no_grad():

            model.token_embedding.weight[1] = (
                torch.tensor([0., 1., 2., 3.])
            )

        x = torch.tensor([[1]])

        logits, _ = model(x)

        torch.testing.assert_close(
            logits[0, 0],
            torch.tensor([0., 1., 2., 3.])
        )

    def test_loss_decreases(self):

        model = BigramLanguageModel(4)

        x = torch.tensor([[0, 1, 2]])
        y = torch.tensor([[1, 2, 3]])

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.1
        )

        _, loss = model(x, y)
        initial_loss = loss.item()

        for _ in range(30):

            optimizer.zero_grad()

            _, loss = model(x, y)

            loss.backward()
            optimizer.step()

        _, final_loss = model(x, y)

        self.assertLess(
            final_loss.item(),
            initial_loss
        )

    def test_generate(self):

        model = BigramLanguageModel(10)

        x = torch.tensor([[1, 2]])

        result = model.generate(
            x,
            max_new_tokens=5
        )

        self.assertEqual(
            result.shape,
            (1, 7)
        )

        self.assertEqual(
            result[:, :2].tolist(),
            x.tolist()
        )

        self.assertGreaterEqual(
            result.min().item(),
            0
        )

        self.assertLess(
            result.max().item(),
            10
        )


if __name__ == "__main__":
    unittest.main()