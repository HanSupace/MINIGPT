# Day 02 — 텐서와 행렬 연산

> **Tensor and Matrix Operations**
>
> 학습 목표: GPT가 사용하는 다차원 데이터를 이해하고 Shape, 행렬곱, Broadcasting, 차원 변환, 자동 미분의 기본 원리를 익힌다.

## 1. 왜 Tensor가 필요한가?

AI는 문장이나 이미지 자체를 계산하는 대신 숫자로 표현한 데이터를 계산한다. Tensor는 이러한 숫자들을 일정한 구조에 담는 자료형이다.

| 종류 | 예시 | Shape |
|---|---|---|
| 스칼라 (0차원) | 5 | () |
| 벡터 (1차원) | [1, 2, 3] | (3,) |
| 행렬 (2차원) | [[1, 2, 3], [4, 5, 6]] | (2, 3) |
| 3차원 텐서 | 여러 행렬의 묶음 | (2, 3, 4) |

```python
import torch

x = torch.tensor([[1, 2, 3], [4, 5, 6]])
print(x.shape)   # torch.Size([2, 3])
print(x.ndim)    # 2
print(x.numel()) # 6
```

- Shape: 각 차원의 크기.
- Dtype: 숫자의 자료형. FP32는 원소당 4바이트.
- Device: 데이터를 계산할 장치.

`torch.randn(2, 3).to(device)`는 표준정규분포 난수 6개를 2행 3열로 생성하고 지정된 장치에 배치하는 코드다. GPU에 보낸다고 계산이 바로 일어나는 것은 아니며, 이후 행렬곱 등의 연산이 그 장치에서 수행된다.

## 2. GPT의 [B, T, C]

한 문장의 각 토큰을 숫자 벡터로 나타내고, 여러 시퀀스를 한꺼번에 처리하면 3차원 텐서가 된다.

- B (Batch): 한 번에 처리하는 시퀀스 개수
- T (Sequence length): 시퀀스의 토큰 개수
- C (Channel): 토큰을 표현하는 특징 벡터의 크기

예: B=2, T=3, C=4

```text
Batch 0                    Batch 1
토큰 0  [0, 1, 2, 3]       토큰 0  [12, 13, 14, 15]
토큰 1  [4, 5, 6, 7]       토큰 1  [16, 17, 18, 19]
토큰 2  [8, 9,10,11]       토큰 2  [20, 21, 22, 23]
```

전체 원소 개수는 2×3×4 = 24개다.

```python
x = torch.arange(24).reshape(2, 3, 4)
assert x.shape == (2, 3, 4)
```

토큰의 특징 벡터를 계산하는 임베딩은 이후 학습한다. 지금은 텐서의 구조를 이해하는 것이 목표다.

## 3. Matmul — 숫자들을 조합하여 새로운 특징 만들기

행렬곱은 한 행렬의 행과 다른 행렬의 열을 각각 곱하고 더하는 연산이다. 입력 특징들을 가중치와 조합할 때 사용하는 기본 연산이다.

$$
(m,k)\times(k,n)=(m,n)
$$

$$
A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},
\quad
B=\begin{bmatrix}1&2\\3&4\\5&6\end{bmatrix}
$$

| 결과 원소 | 계산 |
|---|---|
| C₁₁ | 1×1 + 2×3 + 3×5 = 22 |
| C₁₂ | 1×2 + 2×4 + 3×6 = 28 |
| C₂₁ | 4×1 + 5×3 + 6×5 = 49 |
| C₂₂ | 4×2 + 5×4 + 6×6 = 64 |

$$
C=AB=\begin{bmatrix}22&28\\49&64\end{bmatrix}
$$

```python
a = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
b = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
c = a @ b
assert c.shape == (2, 2)
torch.testing.assert_close(c, torch.tensor([[22., 28.], [49., 64.]]))
```

`@`와 `torch.matmul()`은 행렬곱, `*`는 원소별 곱셈이다. 이 차이를 기억한다.

## 4. Broadcasting — 각 데이터에 같은 bias를 더하기

크기가 다른 텐서끼리도 규칙에 맞으면 연산할 수 있다.

$$
\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}
+\begin{bmatrix}10&20&30\end{bmatrix}
=\begin{bmatrix}11&22&33\\14&25&36\end{bmatrix}
$$

오른쪽 차원부터 비교한다. 크기가 같거나, 하나가 1이거나, 대응 차원이 없는 경우 호환된다.

| 연산 | 결과 Shape |
|---|---|
| (2,3) + (3,) | (2,3) |
| (2,3) + (2,1) | (2,3) |
| (2,3,4) + (4,) | (2,3,4) |
| (2,3) + (4,) | 오류 |

```python
x = torch.tensor([[1, 2, 3], [4, 5, 6]])
bias = torch.tensor([10, 20, 30])
y = x + bias
```

이 원리는 다음 날 배울 신경망의 Linear 연산 `Y = X @ W + b`에서 편향 b를 더할 때 사용된다.

## 5. Reshape, Transpose, Contiguous

같은 숫자를 계산 목적에 맞게 다른 형태로 바꾸기도 한다.

| 연산 | 목적 |
|---|---|
| reshape() | 원소의 개수를 유지하며 형태 변경 |
| transpose() | 두 차원의 순서를 교환 |
| contiguous() | 연속적인 메모리 배치 확보 |
| view() | 호환되는 메모리 배치에서 형태 변경 |

```text
원본 (2,3)       reshape(3,2)      transpose(0,1)
[1, 2, 3]       [1, 2]            [1, 4]
[4, 5, 6]       [3, 4]            [2, 5]
                [5, 6]            [3, 6]
```

Transpose는 메모리의 데이터 복사 없이 읽는 순서를 바꿀 수 있다. 따라서 `view()`가 실패할 수 있으며 `reshape()` 또는 `contiguous().view()`로 해결한다.

```python
x = torch.tensor([[1, 2, 3], [4, 5, 6]])
y = x.transpose(0, 1)
print(y.is_contiguous()) # False

fixed = y.contiguous().view(-1)
print(fixed)             # [1, 4, 2, 5, 3, 6]
```

### GPT에서 왜 Transpose가 필요한가?

Attention에서는 토큰별 특징 벡터끼리 비교한다. Q와 K가 각각 (3,4)라면 그대로 곱할 수 없으므로 K의 마지막 두 차원을 교환한다.

$$
QK^T:(3,4)\times(4,3)=(3,3)
$$

결과는 세 토큰 사이의 관계 점수다. Attention의 구체적인 구현은 이후 배우게 된다.

## 6. Autograd — 가중치를 어떻게 개선할지 알아내기

신경망 학습은 Loss를 감소시키도록 가중치를 수정하는 과정이다. 이를 위해 미분으로 값의 변화 방향과 민감도를 계산한다.

$$
y=x^2,\quad \frac{dy}{dx}=2x
$$

x=3이면 y=9, gradient=6이다.

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()

print(y.item())       # 9.0
print(x.grad.item())  # 6.0
```

`requires_grad=True`로 연산을 추적하고 `backward()`로 미분한다. 아직 파라미터가 수정된 것은 아니다.

## 7. 개념들의 연결과 복습

```mermaid
flowchart TD
    A["입력 데이터를 Tensor로 표현"] --> B["Shape 확인"]
    B --> C["Matmul로 특징 변환"]
    C --> D["Broadcasting으로 편향 적용"]
    D --> E["필요한 차원 변환"]
    E --> F["Autograd로 기울기 계산"]
    F --> G["Day 03: 신경망 학습"]
```

**스스로 설명할 수 있어야 할 것**

1. Tensor와 Shape가 필요한 이유는 무엇인가?
2. (2,3) @ (3,4)의 결과는 왜 (2,4)인가?
3. Transpose와 Reshape의 차이는 무엇인가?
4. backward()를 했을 때 무엇이 바뀌는가?

> 실습 파일: `scripts/day02_tensor.py`  
> 실제 테스트 결과는 아직 확인되지 않았다.

