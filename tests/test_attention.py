import unittest

import torch

from models.attention import (
    QKVProjection,
    attention_scores,
    set_example_weights
)


class TestAttention(unittest.TestCase):

    def test_shapes(self):

        B = 2
        T = 4
        C = 8
        D = 3

        x = torch.randn(B, T, C)

        model = QKVProjection(C, D)

        q, k, v, scores = model(x)

        self.assertEqual(q.shape, (B, T, D))
        self.assertEqual(k.shape, (B, T, D))
        self.assertEqual(v.shape, (B, T, D))
        self.assertEqual(scores.shape, (B, T, T))

    def test_manual_scores(self):

        q = torch.tensor([
            [
                [1., 0.],
                [0., 2.],
                [1., 2.]
            ]
        ])

        k = torch.tensor([
            [
                [1., 2.],
                [1., 0.],
                [2., 2.]
            ]
        ])

        expected = torch.tensor([
            [
                [1., 1., 2.],
                [4., 0., 4.],
                [5., 1., 6.]
            ]
        ])

        scores = attention_scores(q, k)

        torch.testing.assert_close(
            scores,
            expected
        )

    def test_fixed_projection(self):

        model = QKVProjection(2, 2)

        set_example_weights(model)

        x = torch.tensor([
            [
                [1., 0.],
                [0., 1.],
                [1., 1.]
            ]
        ])

        q, k, v, scores = model(x)

        expected_q = torch.tensor([
            [[1., 0.], [0., 2.], [1., 2.]]
        ])

        expected_k = torch.tensor([
            [[1., 2.], [1., 0.], [2., 2.]]
        ])

        expected_v = torch.tensor([
            [[2., 0.], [0., 3.], [2., 3.]]
        ])

        expected_scores = torch.tensor([
            [[1., 1., 2.],
             [4., 0., 4.],
             [5., 1., 6.]]
        ])

        torch.testing.assert_close(q, expected_q)

        torch.testing.assert_close(k, expected_k)

        torch.testing.assert_close(v, expected_v)

        torch.testing.assert_close(
            scores,
            expected_scores
        )

    def test_batch_independence(self):

        model = QKVProjection(8, 3)

        x = torch.randn(2, 4, 8)

        _, _, _, batch_scores = model(x)

        _, _, _, single_scores = model(x[:1])

        torch.testing.assert_close(
            batch_scores[:1],
            single_scores
        )


if __name__ == "__main__":
    unittest.main()