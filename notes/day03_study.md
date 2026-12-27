# Day 03 — 신경망 학습과 역전파

> **Neural Network Training and Backpropagation**
>
> 학습 목표: 신경망이 입력의 특징을 변환하고 예측한 뒤, 오답을 이용해 가중치를 개선하는 과정을 이해한다.

## 1. AI는 무엇을 학습하는가?

입력과 정답 사이의 관계를 학습하여 새로운 입력에도 적절한 예측을 하는 것이 목표다. 학습으로 얻는 것은 조정된 가중치(Weight)와 편향(Bias)이다.

오늘의 분류 문제는 두 좌표의 부호에 따라 클래스를 구분하는 XOR 형태다.

| 입력 좌표 | 정답 클래스 |
|---|---:|
| (-1, -1) | 0 |
| (-1, 1) | 1 |
| (1, -1) | 1 |
| (1, 1) | 0 |

모델이 처음 보는 좌표도 분류할 수 있도록 학습한다.

## 2. Linear와 은닉층 — 입력을 새로운 특징으로 변환

$$
Y=XW+b
$$

가중치 W는 각 입력이 결과에 얼마나 영향을 주는지 조절하는 숫자이고, Bias b는 결과를 이동시키는 숫자다.

입력 [2, 3]에 다음 가중치를 사용하고 b=0이라고 가정하자.

$$
[2,3]\begin{bmatrix}1&-1&0.5\\1&1&2\end{bmatrix}
=[5,1,7]
$$

두 개의 원래 입력을 세 개의 새로운 특징으로 바꿨다. 예시에서는 합, 차이, 가중합이라는 특징이 만들어졌다. 실제로 어떤 특징을 만드는지는 학습으로 결정된다.

**은닉층(Hidden Layer)**은 입력층과 출력층 사이에서 예측에 유용한 특징을 만드는 중간 계산층이다. 오늘의 모델은 16개의 은닉 특징을 사용한다.

## 3. ReLU — 왜 비선형성이 필요한가?

Linear만 연속해서 사용하면 하나의 Linear로 합쳐진다.

$$
3(2x+1)+2=6x+5
$$

직선 하나로는 XOR처럼 복잡한 분류 경계를 만들 수 없다. 그래서 활성화 함수인 ReLU를 중간에 사용한다.

$$
\mathrm{ReLU}(x)=\max(0,x)
$$

| x | ReLU(x) | ReLU(-x) | 두 값의 합 |
|---:|---:|---:|---:|
| -2 | 0 | 2 | 2 |
| -1 | 0 | 1 | 1 |
| 0 | 0 | 0 | 0 |
| 1 | 1 | 0 | 1 |
| 2 | 2 | 0 | 2 |

두 ReLU를 조합해 V자 모양의 절댓값 함수가 만들어진다. 이러한 꺾인 함수들을 조합하면 복잡한 비선형 패턴을 표현할 수 있다.

## 4. Forward — 특징으로부터 최종 예측 만들기

```python
def forward(x, params):
    w1, b1, w2, b2 = params
    z = x @ w1 + b1
    h = torch.clamp(z, min=0)
    logits = h @ w2 + b2
    return logits
```

```mermaid
flowchart LR
    A["입력 X (192,2)"] --> B["Linear (192,16)"]
    B --> C["ReLU (192,16)"]
    C --> D["Linear (192,2)"]
    D --> E["Logits"]
```

첫 번째 Linear는 은닉 특징을 만들고 마지막 Linear는 클래스별 점수를 출력한다. 두 계산 방식은 동일하지만 출력의 사용 목적이 다르다.

| 파라미터 | Shape | 개수 |
|---|---|---:|
| W1 | (2,16) | 32 |
| b1 | (16,) | 16 |
| W2 | (16,2) | 32 |
| b2 | (2,) | 2 |
| 합계 | | 82 |

Shape는 사람이 설계하고 수치 자체는 초기화 이후 학습으로 수정한다.

## 5. Logits와 Softmax — 점수를 확률로 해석

Logits는 모델이 출력한 정규화되지 않은 예측 점수다. 예를 들어 클래스 0과 클래스 1의 점수가 [1, 0]이라고 가정하자.

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

| 클래스 | Logit | Softmax 확률 |
|---|---:|---:|
| 0 | 1 | 73.11% |
| 1 (정답) | 0 | 26.89% |

Logits의 합이 1일 필요는 없다. Softmax를 적용하면 합이 1인 확률 분포로 해석할 수 있다.

## 6. Cross-entropy — 예측을 얼마나 개선해야 할까?

정답인지 오답인지만 구분하면 얼마나 잘 예측했는지 알기 어렵다. Cross-entropy는 정답 확률에 따라 손실을 계산한다.

$$
L=-\ln(p_{\text{정답}})
$$

| 정답 확률 | Loss |
|---:|---:|
| 10% | 2.3026 |
| 50% | 0.6931 |
| 85% | 0.1625 |

현재 예제는 정답 확률이 26.89%이므로 Loss는 약 1.3133이다.

```python
def cross_entropy(logits, targets):
    rows = torch.arange(logits.shape[0], device=logits.device)
    correct_logits = logits[rows, targets]
    log_sum = torch.logsumexp(logits, dim=1)
    loss = (log_sum - correct_logits).mean()
    return loss
```

두 데이터를 넣었을 때의 동작을 보면:

```python
logits = torch.tensor([[2.0, 1.0], [0.5, 3.0]])
targets = torch.tensor([0, 1])
```

| 단계 | 근삿값 | 의미 |
|---|---|---|
| rows | [0,1] | 각 데이터의 행 번호 |
| correct_logits | [2.0,3.0] | 각 정답 클래스의 점수 |
| log_sum | [2.3133,3.0789] | 전체 클래스의 logsumexp |
| 차이 | [0.3133,0.0789] | 샘플별 Loss |
| 평균 | 0.1961 | 모델의 평균 Loss |

정답 점수만 높다고 좋은 것이 아니라 오답에 비해 상대적으로 높아야 한다. PyTorch의 CrossEntropyLoss에는 Softmax를 중복 적용하지 않는다.

## 7. Backward와 AdamW — 실제로 어떻게 학습하는가?

Backward는 Loss가 각 값의 변화에 얼마나 민감한지 Gradient를 계산하는 과정이다. 예를 들어 앞의 [1,0] logits에서 정답이 클래스 1일 때 Logits의 Gradient는 다음과 같다.

$$
[0.7311,0.2689]-[0,1]=[+0.7311,-0.7311]
$$

- 양수: 해당 점수를 올리면 Loss가 증가하는 방향
- 음수: 해당 점수를 올리면 Loss가 감소하는 방향

실제 모델은 Logits 자체가 아니라 가중치와 편향을 학습한다. 역전파를 통해 모든 파라미터의 Gradient를 계산한 후 AdamW가 수정한다.

AdamW는 기존 Gradient 정보까지 활용하여 파라미터를 업데이트하는 Optimizer다. Learning rate는 수정 크기를 조절하고 Weight decay는 가중치의 크기를 조절하는 규제에 사용된다.

### 핵심 학습 루프

```python
logits = forward(x, params)
loss = cross_entropy(logits, y)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

| 실행 순서 | 변하는 값 |
|---|---|
| Forward | 예측값 |
| Loss | 손실값 |
| Zero grad | 이전 Gradient 초기화 |
| Backward | 새로운 Gradient 계산 |
| Step | 실제 가중치와 편향 수정 |

## 8. 학습 1회의 숫자 예시

입력 1, 정답 클래스 1, 초기 가중치 [0,0]인 아주 단순한 분류기를 가정한다.

| 단계 | 결과 |
|---|---|
| Forward | logits [0,0], 정답 확률 50% |
| Loss | 0.6931 |
| Backward | gradient [0.5,-0.5] |
| AdamW 첫 업데이트 (lr=0.03) | 가중치 약 [-0.03,0.03] |
| 다시 Forward | 정답 확률 약 51.5%, Loss 약 0.6636 |

모델은 같은 데이터를 수정된 가중치로 다시 예측한다. 한 번의 수정으로 완벽해지지 않더라도 반복하면서 공통적인 패턴을 학습할 수 있다. 위 값은 이해를 위한 단순 모델의 계산 예시다.

## 9. Batch / Epoch / Validation

```mermaid
flowchart TD
    A["학습 데이터 192개"] --> B["순전파 → 평균 Loss"]
    B --> C["역전파 → 가중치 1회 수정"]
    C --> D["학습 및 검증 성능 평가"]
    D -->|"다음 Epoch"| A
```

- Batch: 한 번에 처리하는 데이터 묶음
- Step: 가중치를 한 번 수정하는 단위
- Epoch: 전체 학습 데이터를 한 번 처리하는 단위
- Validation: 학습하지 않은 데이터로 성능 확인. 파라미터 수정 금지.

오늘은 학습 데이터 192개를 한 번에 처리하고 100 Epoch 동안 학습하였다. 작은 배치 Overfit 테스트는 학습 루프가 기본적으로 작동하는지 확인하기 위한 별도 실험이다.

## 10. 실제 결과와 해석

| Epoch | Train Loss | Val Loss | Val Acc |
|---:|---:|---:|---:|
| 10 | 0.1522 | 0.1590 | 100% |
| 20 | 0.0097 | 0.0104 | 100% |
| 100 | 0.0003 | 0.0003 | 100% |

정확도가 이미 100%여도 모델이 정답에 더 높은 확률을 부여하면 Cross-entropy가 계속 감소할 수 있다. 검증 데이터 64개를 모두 분류한 결과는 이번 단순 합성 데이터 문제에 한정된다.

## 11. GPT와의 연결

지금 모델은 두 좌표를 받아 두 클래스의 Logits를 예측한다. GPT는 텍스트에서 다음 토큰을 예측한다. Transformer 구조는 아직 배우지 않았지만 Loss, Backward, Optimizer를 사용하는 기본 학습 원리는 같다.

**복습 질문**

1. 왜 첫 번째 Linear는 특징 변환, 마지막 Linear는 Logits라고 부르는가?
2. ReLU가 없다면 왜 여러 Linear를 하나로 합칠 수 있는가?
3. Cross-entropy, Backward, AdamW는 각각 무엇을 변경하는가?
4. 정확도가 100%인데도 Loss가 줄어드는 이유는?

> 실습 파일: `scripts/day03_nn.py`  
> Epoch 출력은 실제 확인했으며 최종 CSV 저장 및 전체 테스트 통과 여부는 아직 미확인이다.

