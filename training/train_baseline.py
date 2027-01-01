import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from tokenizer.bpe import BPETokenizer
from models.bigram import BigramLanguageModel
from models.baseline import ContextLanguageModel

from training.train_bigram import (
    TRAIN_TEXTS,
    VAL_TEXTS,
    make_windows,
    select_device
)


SEED = 42
SAMPLE_SEED = 123
BLOCK_SIZE = 4
EMBED_DIM = 16
STEPS = 100
LEARNING_RATE = 0.05
PROMPT = "i like "
NEW_TOKENS = 20

def build_model(config):

    vocab_size = config["vocab_size"]

    if config["model_type"] == "bigram":

        return BigramLanguageModel(
            vocab_size
        )

    if config["model_type"] == "context":

        return ContextLanguageModel(
            vocab_size,
            config["embed_dim"]
        )

    raise ValueError("Unknown model type")


@torch.no_grad()
def evaluate(model, x, y):

    model.eval()

    _, loss = model(x, y)

    return loss.item()


def train_model(
    model,
    optimizer,
    x_train,
    y_train,
    x_val,
    y_val
):

    for step in range(1, STEPS + 1):

        model.train()

        optimizer.zero_grad()

        _, loss = model(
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

        if step % 20 == 0:

            train_loss = evaluate(
                model,
                x_train,
                y_train
            )

            val_loss = evaluate(
                model,
                x_val,
                y_val
            )

            print(
                f"Step {step:3d} | "
                f"Train: {train_loss:.4f} | "
                f"Val: {val_loss:.4f}"
            )

@torch.no_grad()
def generate(
    model,
    idx,
    max_new_tokens,
    mode="sampling",
    seed=SAMPLE_SEED
):

    model.eval()

    if mode not in ("greedy", "sampling"):
        raise ValueError("Unknown generation mode")

    rng = torch.Generator(device="cpu")
    rng.manual_seed(seed)

    for _ in range(max_new_tokens):

        # 최대 두 토큰을 모델에 입력
        logits, _ = model(idx[:, -2:])

        # 가장 마지막 위치의 예측 점수
        logits = logits[:, -1, :]

        if mode == "greedy":

            idx_next = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

        else:

            probs = F.softmax(
                logits,
                dim=-1
            )

            idx_next = torch.multinomial(
                probs.cpu(),
                num_samples=1,
                generator=rng
            ).to(idx.device)

        idx = torch.cat(
            (idx, idx_next),
            dim=1
        )

    return idx
def save_checkpoint(
    path,
    model,
    optimizer,
    config,
    tokenizer
):

    checkpoint = {

        "step": STEPS,

        "model_state": model.state_dict(),

        "optimizer_state": optimizer.state_dict(),

        "config": config,

        "tokenizer_merges": tokenizer.merges,

        "train_texts": TRAIN_TEXTS,

        "val_texts": VAL_TEXTS,

        "torch_version": str(torch.__version__)
    }

    # 기존 파일 덮어쓰기 방지
    with Path(path).open("xb") as file:

        torch.save(checkpoint, file)


def load_checkpoint(path, device):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    tokenizer = BPETokenizer(
        merges=checkpoint["tokenizer_merges"]
    )

    assert tokenizer.vocab_size == config["vocab_size"]

    model = build_model(config).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state"]
    )

    model.eval()

    return model, optimizer, tokenizer, config

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "xpu", "cuda", "auto"]
    )

    parser.add_argument(
        "--out",
        default="checkpoints/v0"
    )

    args = parser.parse_args()

    device = select_device(args.device)

    if device.type == "cpu":
        torch.set_num_threads(1)

    output_dir = Path(args.out)

    # 기존 실험 결과 보존
    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    print("Device:", device)
    print("PyTorch:", torch.__version__)

    # Day 06과 동일한 데이터 및 BPE 설정

    tokenizer = BPETokenizer.train(
        TRAIN_TEXTS,
        vocab_size=272
    )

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

    x_train, y_train = make_windows(
        train_docs,
        BLOCK_SIZE
    )

    x_val, y_val = make_windows(
        val_docs,
        BLOCK_SIZE
    )

    x_train = x_train.to(device)
    y_train = y_train.to(device)

    x_val = x_val.to(device)
    y_val = y_val.to(device)

    prompt_ids = tokenizer.encode(PROMPT)

    prompt = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=device
    )

    for model_type in ("bigram", "context"):

        torch.manual_seed(SEED)

        config = {
            "model_type": model_type,
            "vocab_size": tokenizer.vocab_size,
            "embed_dim": EMBED_DIM,
            "block_size": BLOCK_SIZE,
            "seed": SEED,
            "sample_seed": SAMPLE_SEED,
            "lr": LEARNING_RATE,
            "steps": STEPS
        }

        model = build_model(config).to(device)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LEARNING_RATE
        )

        print("\nModel:", model_type)

        params = sum(
            p.numel()
            for p in model.parameters()
        )

        print("Parameters:", params)

        initial_loss = evaluate(
            model, x_train, y_train
        )

        print("Initial Loss:", initial_loss)

        train_model(
            model,
            optimizer,
            x_train,
            y_train,
            x_val,
            y_val
        )

        final_train = evaluate(
            model, x_train, y_train
        )

        final_val = evaluate(
            model, x_val, y_val
        )

        assert final_train < initial_loss

        print("Final Train:", final_train)
        print("Final Val:", final_val)

        # 두 가지 생성 방식 비교

        before_samples = {}

        for mode in ("greedy", "sampling"):

            result = generate(
                model,
                prompt,
                NEW_TOKENS,
                mode=mode
            )

            assert result.shape[1] == (
                len(prompt_ids) + NEW_TOKENS
            )

            assert result.min().item() >= 0

            assert (
                result.max().item()
                < tokenizer.vocab_size
            )

            before_samples[mode] = result

            text = tokenizer.decode(
                result[0].tolist(),
                errors="replace"
            )

            print(mode, repr(text))

        # Checkpoint 저장 전 logits

        model.eval()

        with torch.no_grad():

            before_logits, _ = model(x_val)

        path = output_dir / f"{model_type}.pt"

        save_checkpoint(
            path,
            model,
            optimizer,
            config,
            tokenizer
        )

        # Checkpoint 복원

        restored, _, restored_tokenizer, _ = (
            load_checkpoint(path, device)
        )

        assert (
            restored_tokenizer.encode(PROMPT)
            == prompt_ids
        )

        with torch.no_grad():

            after_logits, _ = restored(x_val)

        torch.testing.assert_close(
            before_logits,
            after_logits,
            rtol=1e-5,
            atol=1e-6
        )

        difference = (
            before_logits - after_logits
        ).abs().max().item()

        print("Max logit difference:", difference)

        for mode in ("greedy", "sampling"):

            restored_result = generate(
                restored,
                prompt,
                NEW_TOKENS,
                mode=mode
            )

            assert torch.equal(
                before_samples[mode],
                restored_result
            )

        print("Checkpoint restore: PASS")


if __name__ == "__main__":
    main()