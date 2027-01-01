import torch
from torch import nn
from torch.nn import functional as F


class ContextLanguageModel(nn.Module):

    def __init__(self, vocab_size, embed_dim=16):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_dim
        )

        self.lm_head = nn.Linear(
            embed_dim * 2,
            vocab_size
        )

    def forward(self, idx, targets=None):

        # [B, T] -> [B, T, C]
        current = self.token_embedding(idx)

        # 직전 토큰의 임베딩
        previous = torch.cat(
            (
                torch.zeros_like(current[:, :1, :]),
                current[:, :-1, :]
            ),
            dim=1
        )

        # [B, T, C] + [B, T, C]
        # -> [B, T, 2C]
        context = torch.cat(
            (previous, current),
            dim=-1
        )

        # [B, T, 2C] -> [B, T, V]
        logits = self.lm_head(context)

        loss = None

        if targets is not None:

            B, T, V = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                targets.reshape(B * T)
            )

        return logits, loss