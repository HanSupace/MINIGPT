# MiniGPT Research Project

28일 동안 GPT를 밑바닥부터 구현하고
오픈소스 LLM 파인튜닝을 학습한다.

## Day 01 - Environment and Benchmark

### Environment

Python: 3.15.3
Executable: C:\Workspace\MINIGPT\.venv\Scripts\python.exe
PyTorch: 2.16.0+xpu
OS: Windows-11-10.0.26300-SP0
XPU available: True
CUDA available: False
XPU build: 20260200
CUDA build: None
Selected device: xpu:0
Device name: Intel(R) Arc(TM) B390 GPU
Smoke test: PASS

### Installation Commands

python -m pip install torch --index-url https://download.pytorch.org/whl/xpu

### Execution Commands

python scripts/check_device.py
python scripts/benchmark_device.py --size 2048

### Benchmark Results

### Day 01 — Benchmark Results

- GPU: Intel(R) Arc(TM) B390 GPU
- PyTorch: 2.16.0+xpu
- Device: xpu:0
- CPU threads: 16
- Matrix shape: (2048, 2048)
- Dtype: torch.float32
- Warm-up: 5
- Repeats: 20

| Metric |       CPU |      XPU |
| ------ | --------: | -------: |
| Mean   | 22.135 ms | 2.483 ms |
| Median | 20.121 ms | 2.437 ms |
| Min    | 17.811 ms | 2.412 ms |

- Speedup: 8.26x
- Numerical check: PASS

Conclusion: Intel Arc B390 successfully accelerated the FP32 matrix multiplication benchmark using the PyTorch XPU backend. The measured speedup applies to this benchmark, not to end-to-end GPT training.

### Known Issues

- 미확인 또는 미해결 사항을 작성한다.

### Data and Model Licenses

Day 01에서는 합성 난수 데이터만 사용한다.
외부 데이터셋과 사전학습 모델은 사용하지 않는다.
