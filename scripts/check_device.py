import platform
import sys

import torch


def is_available(kind: str) -> bool: #문자열로 kind(장치) 받고 getattr로 속성 가져오기
    backend = getattr(torch, kind, None)

    if backend is None:
        return False

    try:
        return backend.is_available()
    except (RuntimeError, OSError) as error:
        print(f"[{kind}] Availability error: {error}")
        return False


def synchronize(device: torch.device) -> None:
    if device.type == "xpu":
        torch.xpu.synchronize(device)

    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def device_name(device: torch.device) -> str:
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)

    if device.type == "cuda":
        return torch.cuda.get_device_name(device)

    return platform.processor() or "CPU"


def smoke_test(device: torch.device) -> None:
    # A: (2, 2), B: (2, 2)
    a = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=torch.float32,
        device=device,
    )

    b = torch.tensor(
        [[5.0, 6.0], [7.0, 8.0]],
        dtype=torch.float32,
        device=device,
    )

    result = a @ b #행렬곱
    synchronize(device)

    expected = torch.tensor(
        [[19.0, 22.0], [43.0, 50.0]],
        dtype=torch.float32,
    )

    assert result.shape == (2, 2) #assert는 조건이 참인지 검사

    torch.testing.assert_close(
        result.cpu(),
        expected,
    )


def select_device() -> torch.device:
    for kind in ("xpu", "cuda"):
        if not is_available(kind):
            continue

        device = torch.device(f"{kind}:0")

        try:
            smoke_test(device)
            return device

        except (RuntimeError, AssertionError, OSError) as error:
            print(f"[{kind}] Smoke test failed: {error}")

    print("[INFO] Using CPU fallback.")
    return torch.device("cpu")


def main() -> None:
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")
    print(f"PyTorch: {torch.__version__}")
    print(f"OS: {platform.platform()}")

    print(f"XPU available: {is_available('xpu')}")
    print(f"CUDA available: {is_available('cuda')}")
    print(f"XPU build: {getattr(torch.version, 'xpu', None)}")
    print(f"CUDA build: {torch.version.cuda}")

    device = select_device()

    print(f"Selected device: {device}")
    print(f"Device name: {device_name(device)}")

    smoke_test(device)
    print("Smoke test: PASS")


if __name__ == "__main__":
    main()