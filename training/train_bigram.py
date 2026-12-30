import argparse

import torch

from tokenizer.bpe import BPETokenizer
from models.bigram import BigramLanguageModel


TRAIN_TEXTS = [
    "i like apples.",
    "i like bananas.",
    "i eat apples.",
    "i eat bananas.",
    "you like pears.",
    "you like apples.",
    "you eat pears.",
    "you eat bananas.",
]

VAL_TEXTS = [
    "i like pears.",
    "you like bananas.",
    "you eat apples.",
]


def select_device(requested):

    if requested == "cpu":
        return torch.device("cpu")

    if requested in ("auto", "xpu"):
        if hasattr(torch, "xpu"):
            if torch.xpu.is_available():
                return torch.device("xpu")

    if requested in ("auto", "cuda"):
        if torch.cuda.is_available():
            return torch.device("cuda")

    print("Requested GPU unavailable. Using CPU.")
    return torch.device("cpu")


def make_windows(documents, block_size):

    xs = []
    ys = []

    for ids in documents:

        for start in range(len(ids) - block_size):

            chunk = ids[
                start:start + block_size + 1
            ]

            x = chunk[:-1]
            y = chunk[1:]

            xs.append(x)
            ys.append(y)

    if not xs:
        raise ValueError("No valid training windows")

    x = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)

    return x, y


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "xpu", "cuda", "auto"],
        default="cpu"
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    device = select_device(args.device)

    print("PyTorch:", torch.__version__)
    print("Device:", device)

    # 1. 학습 데이터로만 BPE 학습

    tokenizer = BPETokenizer.train(
        TRAIN_TEXTS,
        vocab_size=272
    )

    vocab_size = tokenizer.vocab_size

    print("Vocabulary size:", vocab_size)

    # 2. 문장별 토큰화

    train_docs = [
        tokenizer.encode(
            text,
            add_special_tokens=True
        )
        for text in TRAIN_TEXTS
    ]

    val_docs = [
        tokenizer.encode(
            text,
            add_special_tokens=True
        )
        for text in VAL_TEXTS
    ]

    # 3. 입력과 정답 만들기

    block_size = 4

    x_train, y_train = make_windows(
        train_docs,
        block_size
    )

    x_val, y_val = make_windows(
        val_docs,
        block_size
    )

    print("First document:", train_docs[0])
    print("First input:", x_train[0].tolist())
    print("First target:", y_train[0].tolist())

    print("Train shape:", x_train.shape)
    print("Val shape:", x_val.shape)

    # Shift 확인
    assert torch.equal(
        x_train[:, 1:],
        y_train[:, :-1]
    )

    assert torch.equal(
        x_val[:, 1:],
        y_val[:, :-1]
    )

    # 4. 장치 이동

    x_train = x_train.to(device)
    y_train = y_train.to(device)

    x_val = x_val.to(device)
    y_val = y_val.to(device)

    # 5. 모델과 Optimizer 생성

    model = BigramLanguageModel(
        vocab_size
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.05
    )

    with torch.no_grad():

        logits, initial_loss = model(
            x_train,
            y_train
        )

        B, T = x_train.shape

        assert logits.shape == (
            B, T, vocab_size
        )

        initial_loss = initial_loss.item()

    print("Initial loss:", initial_loss)

    # 6. 학습

    steps = 100

    model.train()

    for step in range(1, steps + 1):

        optimizer.zero_grad()

        logits, loss = model(
            x_train,
            y_train
        )

        assert torch.isfinite(loss).item()

        loss.backward()

        for p in model.parameters():
            assert p.grad is not None
            assert torch.isfinite(
                p.grad
            ).all().item()

        optimizer.step()

        if step % 10 == 0:

            model.eval()

            with torch.no_grad():

                _, train_loss = model(
                    x_train,
                    y_train
                )

                _, val_loss = model(
                    x_val,
                    y_val
                )

            print(
                f"Step {step:3d} | "
                f"Train Loss: {train_loss.item():.4f} | "
                f"Val Loss: {val_loss.item():.4f}"
            )

            model.train()

    # 7. 학습 결과 검증

    model.eval()

    with torch.no_grad():

        _, final_loss = model(
            x_train,
            y_train
        )

        final_loss = final_loss.item()

    assert final_loss < initial_loss

    # 8. 문장 생성

    prompt = "i like"

    prompt_ids = tokenizer.encode(prompt)

    context = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=20
    )

    assert generated.shape == (
        1,
        len(prompt_ids) + 20
    )

    assert generated.min().item() >= 0
    assert generated.max().item() < vocab_size

    generated_ids = generated[0].tolist()

    print("Prompt:", prompt)
    print("Generated IDs:", generated_ids)

    print(
        "Generated text:",
        tokenizer.decode(
            generated_ids,
            errors="replace"
        )
    )

    print("All checks: PASS")


if __name__ == "__main__":
    main()