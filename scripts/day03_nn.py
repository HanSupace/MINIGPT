import csv
from pathlib import Path

import torch

torch.manual_seed(42)

device = torch.device("cpu")

print("PyTorch:", torch.__version__)
print("Device:", device)

centers = torch.tensor([
    [-1.0, -1.0],
    [-1.0,  1.0],
    [ 1.0, -1.0],
    [ 1.0,  1.0]
])

x = centers.repeat_interleave(64, dim=0)

x = x + torch.randn_like(x) * 0.15

y = torch.tensor(
    [0, 1, 1, 0]
).repeat_interleave(64)

indices = torch.randperm(256)

train_idx = indices[:192]
val_idx = indices[192:]

assert set(train_idx.tolist()).isdisjoint(
    val_idx.tolist()
)

x_train = x[train_idx].to(device)
y_train = y[train_idx].to(device)

x_val = x[val_idx].to(device)
y_val = y[val_idx].to(device)

assert x_train.shape == (192, 2)
assert y_train.shape == (192,)

assert x_val.shape == (64, 2)
assert y_val.shape == (64,)

print("Train:", x_train.shape)
print("Validation:", x_val.shape)

def make_params():
    w1 = (
        torch.randn(2, 16, device=device) * 0.3
    ).requires_grad_()

    b1 = torch.zeros(
        16,
        device=device,
        requires_grad=True
    )

    w2 = (
        torch.randn(16, 2, device=device) * 0.3
    ).requires_grad_()

    b2 = torch.zeros(
        2,
        device=device,
        requires_grad=True
    )

    return w1, b1, w2, b2

params = make_params()

total = sum(p.numel() for p in params)

assert total == 82

print("Parameters:", total)




def forward(x, params):
    w1, b1, w2, b2 = params

    z = x @ w1 + b1

    h = torch.clamp(z, min=0)

    logits = h @ w2 + b2

    return logits

logits = forward(x_train, params)

assert logits.shape == (192, 2)

print("Logits shape:", logits.shape)



def cross_entropy(logits, targets):
    rows = torch.arange(
        logits.shape[0],
        device=logits.device
    )

    correct_logits = logits[rows, targets]

    log_sum = torch.logsumexp(logits, dim=1)

    loss = (log_sum - correct_logits).mean()

    return loss


test_logits = torch.tensor([
    [2.0, 1.0],
    [0.5, 3.0]
], device=device)

test_targets = torch.tensor(
    [0, 1],
    device=device
)

my_loss = cross_entropy(
    test_logits,
    test_targets
)

criterion = torch.nn.CrossEntropyLoss()

reference_loss = criterion(
    test_logits,
    test_targets
)

torch.testing.assert_close(
    my_loss,
    reference_loss
)

print("Cross-entropy test: PASS")


def train_step(x, y, params, optimizer):
    # 1. 예측
    logits = forward(x, params)

    # 2. 손실 계산
    loss = cross_entropy(logits, y)

    assert torch.isfinite(loss).item()

    # 3. 이전 gradient 제거
    optimizer.zero_grad()

    # 4. 역전파
    loss.backward()

    # Gradient 검증
    for p in params:
        assert p.grad is not None
        assert torch.isfinite(p.grad).all().item()

    # 5. 파라미터 수정
    optimizer.step()

    return loss.item()


def evaluate(x, y, params):
    with torch.no_grad():
        logits = forward(x, params)

        loss = cross_entropy(logits, y)

        predicted = logits.argmax(dim=1)

        accuracy = (
            predicted == y
        ).float().mean()

    return loss.item(), accuracy.item()


tiny_x = torch.cat([
    x_train[y_train == 0][:4],
    x_train[y_train == 1][:4]
])

tiny_y = torch.tensor(
    [0, 0, 0, 0, 1, 1, 1, 1],
    device=device
)

tiny_params = make_params()

tiny_optimizer = torch.optim.AdamW(
    tiny_params,
    lr=0.03
)

initial_loss, _ = evaluate(
    tiny_x, tiny_y, tiny_params
)

for step in range(120):
    train_step(
        tiny_x,
        tiny_y,
        tiny_params,
        tiny_optimizer
    )

final_loss, accuracy = evaluate(
    tiny_x, tiny_y, tiny_params
)

print("Tiny batch initial loss:", initial_loss)
print("Tiny batch final loss:", final_loss)
print("Tiny batch accuracy:", accuracy)

assert final_loss < initial_loss
assert final_loss < 0.1

print("Tiny overfit test: PASS")

params = make_params()

optimizer = torch.optim.AdamW(
    params,
    lr=0.03,
    weight_decay=0.01
)

history = []

initial_train_loss, train_acc = evaluate(
    x_train, y_train, params
)

val_loss, val_acc = evaluate(
    x_val, y_val, params
)

history.append([
    0,
    initial_train_loss,
    val_loss,
    train_acc,
    val_acc
])

for epoch in range(1, 101):
    train_step(
        x_train,
        y_train,
        params,
        optimizer
    )

    train_loss, train_acc = evaluate(
        x_train, y_train, params
    )

    val_loss, val_acc = evaluate(
        x_val, y_val, params
    )

    history.append([
        epoch,
        train_loss,
        val_loss,
        train_acc,
        val_acc
    ])

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2%}"
        )

output_dir = (
    Path(__file__).resolve().parent.parent
    / "experiments"
)

output_dir.mkdir(exist_ok=True)

output_path = output_dir / "day03_loss.csv"

with output_path.open(
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ])

    writer.writerows(history)

print("Saved:", output_path)

assert train_loss < initial_train_loss

print("Day 03: ALL TESTS PASSED")