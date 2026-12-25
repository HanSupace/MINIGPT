# Day 02 — 텐서와 행렬 연산

- 날짜: 2026-12-25
- 학습 주제: Tensor, Shape, Matmul, Broadcasting, Autograd
- 실습 파일: `scripts/day02_tensor.py`

## 1. Tensor

숫자를 다차원 배열 형태로 저장하는 자료형이다.

| 종류       | 차원  | Shape 예시 |
| ---------- | ----- | ---------- |
| 스칼라     | 0차원 | ()         |
| 벡터       | 1차원 | (3,)       |
| 행렬       | 2차원 | (2, 3)     |
| 3차원 텐서 | 3차원 | (2, 3, 4)  |

### 핵심 코드

- `torch.tensor()`: 지정한 숫자로 텐서 생성
- `torch.randn(2, 3)`: 랜덤 숫자로 2행 3열 텐서 생성
- `x.shape`: 텐서의 각 차원 크기
- `x.ndim`: 차원 개수
- `x.numel()`: 전체 원소 개수
- `x.to(device)`: 지정한 장치로 텐서 이동

## 2. GPT의 [B, T, C]

- B (Batch): 한 번에 처리하는 시퀀스 개수
- T (Time): 시퀀스의 토큰 개수
- C (Channel): 토큰을 표현하는 벡터의 크기

Shape가 (2, 3, 4)라면 전체 원소 개수는 24개이다.

## 3. Matmul

행렬곱은 한 행렬의 행과 다른 행렬의 열을 곱하고 더하는 연산이다.

- `a @ b`: 행렬곱
- `a * b`: 원소별 곱셈
- (m, k) @ (k, n) → (m, n)

GPT 내부의 주요 연산에 행렬곱이 사용된다.

## 4. Broadcasting

Shape가 다른 텐서끼리 일정한 규칙에 따라 연산하는 기능이다.

- (2, 3) + (3,) → (2, 3)
- (2, 3, 4) + (4,) → (2, 3, 4)

오른쪽 차원부터 비교하여 크기가 같거나, 한쪽이 1이거나, 대응 차원이 없는 경우 적용할 수 있다.

## 5. 텐서 형태 변경

- `reshape()`: 원소 개수를 유지하며 Shape 변경
- `transpose()`: 두 차원의 순서 교환
- `view()`: 기존 메모리를 공유하면서 호환되는 형태로 변경
- `contiguous()`: 연속적인 메모리 배치 확보

Transpose 이후 view 오류가 발생하면 reshape 또는 contiguous를 사용할 수 있다.

## 6. Autograd

PyTorch가 자동으로 미분값을 계산하는 기능이다.

- `requires_grad=True`: 미분에 필요한 연산 추적
- `y.backward()`: 역방향 미분 계산
- `x.grad`: 계산된 기울기 확인

예제: y = x², x = 3

- 함숫값: 9
- 미분값: 6

Gradient는 모델의 파라미터를 조정하는 데 사용된다.

## 7. GPT와의 연결

- Tensor: 입력과 파라미터 표현
- Matmul: 신경망과 Attention 연산
- Broadcasting: Bias 등의 연산
- Reshape/Transpose: 텐서 차원 변환
- Autograd: 모델 학습에 필요한 기울기 계산
