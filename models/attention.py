import argparse

import torch
from torch import nn


def attention_scores(q, k):

    return q @ k.transpose(-2, -1)


class QKVProjection(nn.Module):

    def __init__(self, embed_dim, head_dim):

        super().__init__()

        self.query = nn.Linear(
            embed_dim,
            head_dim,
            bias=False
        )

        self.key = nn.Linear(
            embed_dim,
            head_dim,
            bias=False
        )

        self.value = nn.Linear(
            embed_dim,
            head_dim,
            bias=False
        )

    def forward(self, x):

        # x: [B, T, C]

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # q, k, v: [B, T, D]

        scores = attention_scores(q, k)

        # scores: [B, T, T]

        return q, k, v, scores

def set_example_weights(model):

        device = model.query.weight.device

        wq = torch.tensor([
            [1., 0.],
            [0., 2.]
        ], device=device)

        wk = torch.tensor([
            [1., 2.],
            [1., 0.]
        ], device=device)

        wv = torch.tensor([
            [2., 0.],
            [0., 3.]
        ], device=device)

        with torch.no_grad():

            model.query.weight.copy_(wq.T)
            model.key.weight.copy_(wk.T)
            model.value.weight.copy_(wv.T)

def main():

        from training.train_bigram import select_device

        parser = argparse.ArgumentParser()

        parser.add_argument(
            "--device",
            default="cpu",
            choices=["cpu", "xpu", "cuda", "auto"]
        )

        args = parser.parse_args()

        device = select_device(args.device)

        print("PyTorch:", torch.__version__)
        print("Device:", device)

        x = torch.tensor([
            [
                [1., 0.],
                [0., 1.],
                [1., 1.]
            ]
        ], device=device)

        model = QKVProjection(
            embed_dim=2,
            head_dim=2
        ).to(device)

        set_example_weights(model)

        with torch.no_grad():

            q, k, v, scores = model(x)

        print("\nX:")
        print(x)

        print("\nQ:")
        print(q)

        print("\nK:")
        print(k)

        print("\nV:")
        print(v)

        print("\nAttention Scores:")
        print(scores)

        print("\nShapes:")

        print("X:", x.shape)
        print("Q:", q.shape)
        print("K:", k.shape)
        print("V:", v.shape)
        print("Scores:", scores.shape)

        expected_scores = torch.tensor([
            [
                [1., 1., 2.],
                [4., 0., 4.],
                [5., 1., 6.]
            ]
        ], device=device)

        assert q.shape == (1, 3, 2)
        assert k.shape == (1, 3, 2)
        assert v.shape == (1, 3, 2)
        assert scores.shape == (1, 3, 3)

        torch.testing.assert_close(
            scores,
            expected_scores
        )

        print("\nAll checks: PASS")


if __name__ == "__main__":
        main()