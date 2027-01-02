# Day 08 — Query · Key · Value 기초

> **QKV Projection · Attention Scores · Tensor Shapes**
>
> 학습 목표: 토큰의 임베딩을 Q, K, V로 변환하고, Q와 K의 내적으로 토큰 간 관련성 점수를 계산하는 구조를 이해한다.

## 1. 왜 Attention이 필요한가?

| 모델 | 다음 토큰 예측에 참고하는 문맥 |
|---|---|
| Day 06 — Bigram | 현재 토큰 하나 |
| Day 07 — Context Model | 직전 토큰 + 현재 토큰 |
| Attention (향후 완성) | 허용된 여러 토큰의 문맥 |

예를 들어 다음 문장을 생각해 보자.

```text
철수는 어제 시장에서 사과를 샀고 집에 돌아와 그것을 먹었다.
```

'그것을'은 앞에 떨어져 있는 '사과를'과 관련이 있다. 하지만 Day 07의 모델은 마지막 두 토큰만 사용하기 때문에 멀리 떨어진 문맥을 충분히 반영하기 어렵다.

Attention은 여러 토큰의 정보를 무조건 합치는 것이 아니라, 현재 위치에서 다른 토큰을 얼마나 참고할지 계산하고 그 정보를 결합하는 구조이다.

오늘은 전체 Attention 중 **QKV 생성과 관련성 점수 계산까지만** 구현한다.

## 2. 전체 코드 실행 흐름

```mermaid
flowchart TD
    X["입력 임베딩 X: B×T×C"]
    X --> Q["Query: XWQ"]
    X --> K["Key: XWK"]
    X --> V["Value: XWV"]
    Q --> S["내적: QKᵀ"]
    K --> S
    S --> R["Attention Scores: B×T×T"]
    R -.-> N["이후 학습: Scaling / Mask / Softmax"]
    N -.-> O["Value 정보 결합"]
    V -.-> O
```

실선은 오늘 구현한 부분, 점선은 앞으로 배울 부분이다. 오늘의 Attention Score는 다음 토큰의 logits가 아니라 토큰 간 정보 교환을 위한 중간 점수이다.

## 3. Q, K, V는 각각 무엇인가?

| 용어 | 직관적 의미 | 역할 |
|---|---|---|
| Query (Q) | 내가 찾고 싶은 정보 | 다른 토큰의 Key와 비교 |
| Key (K) | 다른 토큰과 비교할 내 특징 | Query와 비교되는 벡터 |
| Value (V) | 실제 전달할 정보 | 이후 Attention 가중치와 결합 |

도서관에서 책을 검색하는 상황에 비유할 수 있다.

- Query: 찾고 싶은 검색어
- Key: 책을 찾기 위한 제목이나 검색 정보
- Value: 실제로 가져올 책의 내용

실제 GPT에서는 검색어나 제목을 사람이 직접 입력하는 것이 아니라, 각 토큰에서 세 종류의 학습 가능한 특징 벡터를 만든다. Q와 K에 반드시 사람이 이해할 수 있는 의미가 따로 붙어 있는 것은 아니다.

## 4. Projection — 같은 임베딩에서 QKV 생성

```python
self.query = nn.Linear(embed_dim, head_dim, bias=False)
self.key = nn.Linear(embed_dim, head_dim, bias=False)
self.value = nn.Linear(embed_dim, head_dim, bias=False)
```

입력 임베딩 X를 서로 다른 Linear 가중치로 변환한다.

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

같은 토큰이라도 세 Linear 층의 가중치가 다르므로 서로 다른 벡터가 만들어진다. 이것을 **Projection(투영)**이라고 한다.

### 실제 코드의 작은 수치 예시

설명을 위해 '나는 / 사과를 / 먹는다'를 각각 하나의 토큰이라고 가정한다. 실제 BPE 토큰화 결과가 아니라 손계산을 위한 예시이다.

```python
x = torch.tensor([
    [[1., 0.],
     [0., 1.],
     [1., 1.]]
])
```

| 토큰 | 입력 임베딩 |
|---|---|
| 나는 | [1, 0] |
| 사과를 | [0, 1] |
| 먹는다 | [1, 1] |

입력 X의 Shape는 [1, 3, 2]이다.

실습에서 사용한 가중치:

$$
W_Q=\begin{bmatrix}1&0\\0&2\end{bmatrix},
\quad W_K=\begin{bmatrix}1&2\\1&0\end{bmatrix},
\quad W_V=\begin{bmatrix}2&0\\0&3\end{bmatrix}
$$

예를 들어 '먹는다'의 임베딩 [1, 1]에서 QKV를 생성하면:

```text
Q = [1, 1] @ [[1, 0], [0, 2]] = [1, 2]
K = [1, 1] @ [[1, 2], [1, 0]] = [2, 2]
V = [1, 1] @ [[2, 0], [0, 3]] = [2, 3]
```

모든 토큰에서 이 연산을 수행한다.

| 토큰 | Q | K | V |
|---|---|---|---|
| 나는 | [1, 0] | [1, 2] | [2, 0] |
| 사과를 | [0, 2] | [1, 0] | [0, 3] |
| 먹는다 | [1, 2] | [2, 2] | [2, 3] |

실제 CPU 실행 결과도 위 표와 일치했다.

### 가중치를 넣을 때 왜 .T를 사용하는가?

```python
with torch.no_grad():
    model.query.weight.copy_(wq.T)
    model.key.weight.copy_(wk.T)
    model.value.weight.copy_(wv.T)
```

PyTorch의 nn.Linear는 내부 저장 가중치 A에 대해 입력을 다음처럼 계산한다.

$$
Y=XA^T+b
$$

위 손계산에서는 XW를 사용했으므로, 내부 A에 W의 전치 행렬을 넣어야 같은 결과를 얻는다. bias=False이므로 b는 사용하지 않는다.

no_grad()와 copy_()는 손계산과 비교할 고정 가중치를 직접 설정하는 용도이고, 실제 학습 과정은 아니다.

## 5. Attention Score — Q와 K의 내적

```python
def attention_scores(q, k):
    return q @ k.transpose(-2, -1)
```

각 토큰의 Query와 모든 토큰의 Key를 비교한다.

$$
S=QK^T
$$

각 위치의 점수는 아래와 같다.

$$
S_{ij}=\sum_d Q_{i,d}K_{j,d}
$$

- i: 정보를 찾는 Query 토큰의 위치
- j: 비교 대상인 Key 토큰의 위치
- d: Q와 K의 특징 차원

### 손계산 — '먹는다'의 Query

```text
Q_먹는다 = [1, 2]

K_나는   = [1, 2] → 1×1 + 2×2 = 5
K_사과를 = [1, 0] → 1×1 + 2×0 = 1
K_먹는다 = [2, 2] → 1×2 + 2×2 = 6
```

따라서 세 번째 Query의 점수는 [5, 1, 6]이다.

전체 점수 행렬:

| Query ↓ / Key → | 나는 | 사과를 | 먹는다 |
|---|---:|---:|---:|
| 나는 | 1 | 1 | 2 |
| 사과를 | 4 | 0 | 4 |
| 먹는다 | 5 | 1 | 6 |

예를 들어 S[2,0]=5는 '먹는다'의 Query와 '나는'의 Key 간의 내적 점수이다.

점수는 아직 확률이 아니며, Q와 K는 서로 다른 가중치로 만들어졌으므로 S[2,0]과 S[0,2]가 같을 필요도 없다.

## 6. 왜 transpose가 필요한가?

Day 02에서 배운 행렬곱이 실제 Attention에 사용된다.

$$
Q=\begin{bmatrix}1&0\\0&2\\1&2\end{bmatrix}
\quad
K=\begin{bmatrix}1&2\\1&0\\2&2\end{bmatrix}
$$

Q와 K는 둘 다 [3, 2]라 바로 행렬곱할 수 없다. K를 전치하면 [2, 3]이 된다.

$$
K^T=\begin{bmatrix}1&1&2\\2&0&2\end{bmatrix}
$$

$$
QK^T=\begin{bmatrix}1&1&2\\4&0&4\\5&1&6\end{bmatrix}
$$

```python
scores = q @ k.transpose(-2, -1)
```

| 단계 | 실제 Shape |
|---|---|
| Q | [1, 3, 2] |
| K | [1, 3, 2] |
| K.transpose(-2, -1) | [1, 2, 3] |
| Q @ Kᵀ | [1, 3, 3] |

- 배치 차원은 변경하지 않는다.
- 각 Query가 각 Key와 내적하도록 마지막 두 차원을 바꾼다.
- 앞 절의 Linear 가중치 .T와 이번 K 전치는 서로 다른 목적의 연산이다.

## 7. 내적 점수가 실제 단어 관련성을 어떻게 알 수 있는가?

**내적 자체는 단어의 의미를 모른다. 모델의 가중치가 학습되어야 다음 토큰 예측에 유용한 관련성 점수를 얻을 수 있다.**

가상의 예:

| 벡터 | 값 |
|---|---|
| 먹는다의 Q | [1, 2] |
| 사과의 K | [1, 2] |
| 자동차의 K | [-1, -2] |

```text
먹는다 Q · 사과 K   = 5
먹는다 Q · 자동차 K = -5
```

내적이 큰 벡터는 방향과 크기 측면에서 높은 점수를 얻는다. 그러나 학습 전에 이런 벡터가 자동으로 만들어지는 것은 아니다. 내적은 cosine similarity와 달리 벡터 크기의 영향도 받는다.

실제 GPT 학습에서는 다음처럼 여러 문장을 사용한다.

```text
나는 사과를 먹는다.
나는 바나나를 먹는다.
나는 자동차를 운전한다.
```

'나는 사과를'까지 입력하고 다음 토큰 '먹는다'를 정답으로 사용한다.

1. 현재 가중치로 Q, K, V를 만든다.
2. Attention을 통해 필요한 문맥 정보를 결합한다.
3. 전체 모델이 다음 토큰 logits를 예측한다.
4. Cross-entropy로 예측과 정답을 비교한다.
5. backward()가 QKV 가중치를 포함한 모델 파라미터의 gradient를 계산한다.
6. AdamW가 그 가중치를 수정한다.

이 과정을 반복하면서 다음 토큰 예측에 유용한 정보가 반영되도록 QKV가 학습된다.

사람이 '사과와 먹는다의 관련성은 5점'이라고 별도로 정답을 주는 것이 아니다. 실제 Attention 점수는 의미적 유사성뿐 아니라 문법, 문맥 등 다양한 관계를 나타낼 수 있다.

**오늘은 이 학습을 실시한 것이 아니라, 그 전에 필요한 QKV 생성 및 내적 계산 구조를 만든 것이다.** 예시 점수는 임의로 설정한 가중치의 결과이지, 모델이 언어의 의미를 배웠다는 증거가 아니다.

## 8. Value는 어디에 쓰이는가?

Q와 K는 정보를 얼마나 참고할지 계산하는 데 사용한다. V는 실제로 전달할 특징 벡터다.

어떤 Query가 세 토큰의 정보를 아래 비율로 참고한다고 가정하자. 비율은 작동 원리 설명용이며 오늘의 Score에서 계산한 값은 아니다.

| 토큰 | 참고 비율 | Value |
|---|---:|---|
| 나는 | 20% | [2, 0] |
| 사과를 | 30% | [0, 3] |
| 먹는다 | 50% | [2, 3] |

$$
0.2[2,0]+0.3[0,3]+0.5[2,3]=[1.4,2.4]
$$

이것은 여러 토큰의 정보를 합친 새로운 특징 벡터다.

오늘은 V를 생성하지만 Score 계산에는 사용하지 않는다. 이후 Softmax 등을 통해 참고 비율을 만든 뒤 V를 결합하게 된다.

## 9. 전체 Tensor Shape — 반드시 알아야 하는 것

실제 실습의 작은 예제는 B=1, T=3, C=2, D=2이다. 일반적인 경우:

| 기호 | 의미 |
|---|---|
| B | Batch 크기 |
| T | 시퀀스의 토큰 수 |
| C | 입력 임베딩 차원 |
| D | QKV 벡터 차원 (head_dim) |

| 단계 | Shape | 예: B=2, T=4, C=8, D=3 |
|---|---|---|
| 입력 X | [B,T,C] | [2,4,8] |
| Q, K, V | [B,T,D] | [2,4,3] |
| K 전치 | [B,D,T] | [2,3,4] |
| Score | [B,T,T] | [2,4,4] |

$$
[B,T,D]\times[B,D,T]\rightarrow[B,T,T]
$$

Attention Score 행렬은 각 시퀀스에서 T×T개의 토큰 간 점수를 계산한다. Day 05의 BPE가 토큰 수를 줄일 수 있다는 점이 Attention 계산량과 연결된다.

## 10. 오늘의 핵심 코드

파일: `models/attention.py`

```python
class QKVProjection(nn.Module):
    def __init__(self, embed_dim, head_dim):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)

        return q, k, v, scores
```

실제 파일의 forward()는 동일 연산을 attention_scores() 함수로 분리한다.

- Linear: 토큰 임베딩에서 서로 다른 특징 벡터 생성.
- transpose: 각 Query와 모든 Key를 비교할 수 있도록 Shape 조정.
- @: 행렬곱으로 전체 토큰 쌍의 점수를 계산.
- return: 오늘의 결과인 Q, K, V 및 Score를 반환.

## 11. 실제 실행 기록

기존 프로젝트의 코드를 수정하지 않고 CPU에서 직접 실행했다.

```powershell
python -m models.attention --device cpu
python -m unittest discover -s tests -p "test_attention.py" -v
```

- PyTorch: 2.16.0+xpu
- 실행 장치: CPU
- OMP/MKL 스레드 수: 1 (실행 환경 설정)

실제 Score 출력:

```text
tensor([[[1., 1., 2.],
         [4., 0., 4.],
         [5., 1., 6.]]])
```

| 검증 | 실제 결과 |
|---|---|
| Q, K, V Shape | [1, 3, 2] |
| Attention Score Shape | [1, 3, 3] |
| 손계산 비교 | PASS |
| QKV Projection | PASS |
| 배치 독립성 | PASS |
| 단위 테스트 | 4/4 PASS |
| XPU 실행 | 미실행 |

### 실습 중 발생한 오류

```text
NameError: name 'QKVProjection' is not defined
```

클래스 정의가 완료되기 전에 클래스 내부에서 main()이 실행되면서 발생했다. set_example_weights(), main(), if __name__ == "__main__": 부분을 클래스 밖으로 이동한 뒤 현재 파일이 실제 실행 및 테스트를 통과했다.

## 12. 오늘 배운 것과 아직 배우지 않은 것

| 구현 | 상태 |
|---|---|
| Q, K, V Projection | 완료 |
| QK 내적 및 Tensor Shape 검증 | 완료 |
| Scaling (점수 크기 조절) | 미학습 |
| Causal Mask (미래 토큰 차단) | 미학습 |
| Softmax (참고 가중치 계산) | 미학습 |
| Value의 가중합 및 전체 Attention | 미학습 |
| 언어 모델에 연결해 QKV 가중치 학습 | 미학습 |

현재 Score 행렬에는 모든 토큰 쌍의 비교 결과가 포함된다. 미래 위치를 막는 Causal Mask가 없기 때문에 GPT의 완성된 Attention으로 바로 사용해서는 안 된다.

### 복습 질문

1. Q, K, V는 각각 어떤 역할이며 왜 서로 다른 Linear 층을 사용하는가?
2. QK 내적의 점수가 단어의 의미를 자동으로 알려 주지 않는 이유는?
3. Q와 K가 [2, 5, 8]이라면 K의 전치 및 Score의 Shape는 무엇인가?
4. Value를 만들었지만 오늘 Score 계산에는 사용하지 않는 이유는?

**오늘의 한 문장 요약**

Attention의 첫 단계로 토큰의 임베딩에서 Query, Key, Value라는 세 특징 벡터를 만들고, Query와 Key의 내적을 통해 토큰 간 관련성 점수 행렬을 계산하는 구조를 배웠다. 실제로 의미 있는 관련성은 이후 언어 모델 전체를 학습할 때 형성된다.

