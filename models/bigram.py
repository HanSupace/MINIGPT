import torch
from torch import nn
from torch.nn import functional as F


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            vocab_size
        )

        # 학습 변화를 쉽게 관찰하기 위해 0으로 초기화
        nn.init.zeros_(self.token_embedding.weight)

    def forward(self, idx, targets=None):

        # idx: [B, T]
        logits = self.token_embedding(idx)

        # logits: [B, T, V]

        loss = None

        if targets is not None:

            B, T, V = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, V),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            # Bigram은 마지막 토큰만 필요
            logits, _ = self(idx[:, -1:])

            # [B, 1, V] -> [B, V]
            logits = logits[:, -1, :]

            # 예측 점수를 확률로 변환
            probs = F.softmax(logits, dim=-1)

            # 확률에 따라 다음 토큰 하나 선택
            idx_next = torch.multinomial(
                probs,
                num_samples=1
            )

            # 기존 토큰 뒤에 새 토큰 추가
            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx