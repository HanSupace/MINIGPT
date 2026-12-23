import argparse
import statistics
from time import perf_counter

import torch

from check_device import (
    device_name,
    select_device,
    synchronize,
)


@torch.no_grad()
def benchmark(
    a_cpu: torch.Tensor,
    b_cpu: torch.Tensor,
    device: torch.device,
    warmup: int,
    repeats: int,
):
    # 입력 데이터 복사 시간은 측정에서 제외한다.
    a = a_cpu.to(device)
    b = b_cpu.to(device)

    # 결과 텐서를 미리 할당한다.
    c = torch.empty(
        (a.shape[0], b.shape[1]),
        dtype=a.dtype,
        device=device,
    )

    # Warm-up
    for _ in range(warmup):
        torch.mm(a, b, out=c)

    synchronize(device)

    times_ms = []

    # 실제 시간 측정
    for _ in range(repeats):
        synchronize(device)

        start = perf_counter()

        torch.mm(a, b, out=c)
        synchronize(device)

        elapsed_ms = (perf_counter() - start) * 1000
        times_ms.append(elapsed_ms)

    # CPU로 결과를 가져오는 시간도 측정에서 제외한다.
    result_cpu = c.cpu()

    assert result_cpu.shape == (
        a_cpu.shape[0],
        b_cpu.shape[1],
    )

    stats = {
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
    }

    return stats, result_cpu


def print_result(device, stats):
    print(f"\nDevice: {device}")
    print(f"Name: {device_name(device)}")
    print(f"Mean: {stats['mean_ms']:.3f} ms")
    print(f"Median: {stats['median_ms']:.3f} ms")
    print(f"Min: {stats['min_ms']:.3f} ms")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)

    args = parser.parse_args()

    if min(args.size, args.warmup, args.repeats) < 1:
        parser.error("All parameters must be positive.")

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")

    n = args.size

    # 같은 입력을 CPU와 GPU에 전달한다.
    a = torch.randn(
        n, n,
        dtype=torch.float32,
        device="cpu",
    )

    b = torch.randn(
        n, n,
        dtype=torch.float32,
        device="cpu",
    )

    print(f"PyTorch: {torch.__version__}")
    print(f"Shape: {tuple(a.shape)}")
    print(f"Dtype: {a.dtype}")
    print(f"Warm-up: {args.warmup}")
    print(f"Repeats: {args.repeats}")
    print(f"CPU threads: {torch.get_num_threads()}")

    # 1. CPU 기준 측정
    cpu = torch.device("cpu")

    cpu_stats, cpu_result = benchmark(
        a, b, cpu,
        args.warmup,
        args.repeats,
    )

    print_result(cpu, cpu_stats)

    # 2. 가속 장치 측정
    accelerator = select_device()

    if accelerator.type == "cpu":
        print("\nAccelerator comparison: SKIPPED")
        return

    try:
        gpu_stats, gpu_result = benchmark(
            a, b, accelerator,
            args.warmup,
            args.repeats,
        )

        # CPU와 GPU 계산 결과가 일치하는지 검증
        torch.testing.assert_close(
            cpu_result,
            gpu_result,
            rtol=1e-3,
            atol=1e-3,
        )

        print_result(accelerator, gpu_stats)
        print("Numerical check: PASS")

        speedup = (
            cpu_stats["median_ms"]
            / gpu_stats["median_ms"]
        )

        print(f"Speedup: {speedup:.2f}x")

    except (RuntimeError, AssertionError, OSError) as error:
        print(f"\nAccelerator benchmark: FAILED")
        print(f"Reason: {error}")
        print("CPU result remains available.")


if __name__ == "__main__":
    main()