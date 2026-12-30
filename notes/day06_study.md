# Day 06 — Bigram Language Model

> **핵심 목표:** 현재 토큰으로 다음 토큰을 예측하도록 가중치를 학습하고, 새로운 문장을 생성한다.

## 1. 오늘 배운 전체 흐름

```mermaid
flowchart TD
    A["학습 문장: i like apples."] --> B["BPE Tokenizer: 숫자로 변환"]
    B --> C["Shift: 입력 x와 정답 y 생성"]
    C --> D["Embedding: 다음 토큰 logits 조회"]
    D --> E["Cross-entropy: 예측과 정답 비교"]
    E --> F["Backward + AdamW: 가중치 수정"]
    F -->|반복| D
    F -->|학습 완료| G["Generate: 다음 토큰 반복 생성"]
    G --> H["Decode: 문자열 복원"]
```

Day 05까지는 텍스트를 숫자로 바꿨다. Day 06부터는 그 숫자로 실제 언어 모델을 학습한다.

Bigram은 현재 토큰 하나만 보고 다음 토큰을 예측하는 모델이다.

$$
P(x_{t+1}\mid x_t)
$$

## 2. BPE — 문자열을 숫자로 변환

실제 학습 문장 중 하나를 사용한다.

```python
tokenizer = BPETokenizer.train(
    TRAIN_TEXTS, vocab_size=272
)

ids = tokenizer.encode(
    "i like apples.",
    add_special_tokens=True
)
```

실제 실행 결과:

```text
[2, 109, 270, 265, 101, 116, 116, 112, 105, 260, 3]
```

|  ID | 실제 토큰 내용  |
| --: | --------------- |
|   2 | BOS (문장 시작) |
| 109 | i               |
| 270 | ` lik`          |
| 265 | `e `            |
| 101 | a               |
| 116 | p               |
| 112 | l               |
| 105 | e               |
| 260 | s.              |
|   3 | EOS (문장 끝)   |

BPE가 입력 텍스트의 조합을 학습해 위와 같이 분리한다. 토큰 경계가 단어 경계와 같을 필요는 없다.

## 3. Shift — 다음 토큰을 정답으로 만들기

언어 모델은 별도의 정답을 사람이 작성할 필요가 없다. 문장의 다음 토큰이 정답이기 때문이다.

```python
chunk = ids[start:start + block_size + 1]

x = chunk[:-1]
y = chunk[1:]
```

block_size = 4일 때 실제 첫 Window:

```text
chunk = [2, 109, 270, 265, 101]
x     = [2, 109, 270, 265]
y     = [109, 270, 265, 101]
```

| 입력 x         | 정답 y         |
| -------------- | -------------- |
| BOS (2)        | i (109)        |
| i (109)        | lik (270)      |
| lik (270)      | e + 공백 (265) |
| e + 공백 (265) | a (101)        |

다음 반복에서는 start가 1 증가하고 Window가 한 칸 이동한다.

```text
x = [109, 270, 265, 101]
y = [270, 265, 101, 116]
```

모든 문서에 이 과정을 반복한다. 실제 학습 데이터는 45개 Window, 검증 데이터는 17개 Window가 되었다. 각 문서 내부에서만 Window를 만들며, 검증 문서는 사전 학습과 가중치 수정에 사용하지 않는다.

## 4. Embedding — 무엇을 학습하는가?

```python
self.token_embedding = nn.Embedding(
    vocab_size, vocab_size
)
nn.init.zeros_(self.token_embedding.weight)
```

초기 가중치는 전부 0인 학습 가능한 표이다. 행은 현재 입력 토큰, 열은 다음 토큰 후보를 의미한다.

$$
W\in\mathbb{R}^{272\times272}
$$

학습 가능한 파라미터가 73,984개이다.

작은 예시(Vocabulary 크기 4)를 생각해 보자. 아래는 이해용 가상의 학습 후 가중치다.

| 현재 토큰 / 다음 후보 |    나는 |    밥을 |  먹는다 |       . |
| --------------------- | ------: | ------: | ------: | ------: |
| 나는                  |     0.1 | **3.0** |     0.2 |    -0.5 |
| 밥을                  |    -0.3 |     0.1 | **3.2** |     0.0 |
| 먹는다                |     0.1 |     0.2 |    -0.1 | **2.8** |
| .                     | **2.0** |     0.1 |     0.3 |    -0.2 |

`나는`을 입력하면 첫 번째 행을 꺼내고, 그 점수로 다음 토큰을 예측한다.

**오늘의 모델 학습 = 이 표의 숫자를 다음 토큰을 잘 예측하도록 수정하는 과정.**

## 5. Forward — logits의 생성과 Shape

```python
logits = self.token_embedding(idx)
```

실제 첫 번째 입력이 [2, 109, 270, 265]이면 W[2], W[109], W[270], W[265]의 행을 각각 조회한다.

각 행은 272개의 후보 점수, 즉 logits를 가진다.

| 데이터 | 실제 Shape   |
| ------ | ------------ |
| 입력 x | [45, 4]      |
| 정답 y | [45, 4]      |
| logits | [45, 4, 272] |

- B = 45: 한 번에 학습할 Window 수
- T = 4: 각 Window의 위치 수
- V = 272: 다음 토큰 후보의 개수

Bigram에서는 Embedding의 행을 바로 logits로 사용한다. 일반적인 GPT에서는 임베딩을 특징 벡터로 사용한 다음 여러 연산을 거쳐 logits를 만든다.

## 6. Loss — 얼마나 틀렸는가?

```python
B, T, V = logits.shape

loss = F.cross_entropy(
    logits.reshape(B * T, V),
    targets.reshape(B * T)
)
```

45개의 Window × 4개의 위치 = 180개의 다음 토큰 분류 문제다. 겹치는 Window에 있는 일부 예측 위치는 중복될 수 있다.

```text
logits: [45, 4, 272] → [180, 272]
target: [45, 4]      → [180]
```

처음에는 모든 가중치가 0이므로 272개 후보의 확률이 같다.

$$
p_{correct}=\frac{1}{272}
$$

$$
L=-\ln(p_{correct})=\ln(272)\approx5.6058
$$

정답 후보의 확률이 높을수록 Loss는 낮아진다. cross_entropy는 원시 logits를 받으므로 학습할 때 Softmax를 별도로 적용하지 않는다.

## 7. Backward + AdamW — 가중치 수정

```python
for step in range(1, steps + 1):
    optimizer.zero_grad()
    logits, loss = model(x_train, y_train)
    loss.backward()
    optimizer.step()
```

실제 첫 번째 학습 쌍을 생각해 보자.

```text
현재 토큰: 2 (BOS)
정답 토큰: 109 (i)
```

1. W[2] 행에서 272개의 예측 점수를 꺼낸다.
2. cross_entropy가 정답 109번 후보의 확률을 평가한다.
3. backward가 각 점수가 Loss에 미치는 영향을 계산한다.
4. AdamW가 gradient에 따라 W를 수정한다.

이 한 쌍만 생각하면 정답 점수를 높이고 다른 점수를 낮추는 방향이다. 실제 전체 배치에서는 모든 학습 쌍의 gradient를 함께 계산한다.

100번 반복하면서 수정된 가중치로 기존 데이터를 다시 예측한다. 검증 데이터로는 Loss만 평가하고 가중치는 수정하지 않는다.

**학습을 통해 얻는 것: 다음 토큰을 예측할 수 있는 가중치 W.**

## 8. Generate — 학습 후에는 정답 없이 문장 생성

```python
@torch.no_grad()
def generate(self, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        logits, _ = self(idx[:, -1:])
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(
            probs, num_samples=1
        )
        idx = torch.cat((idx, idx_next), dim=1)

    return idx
```

실제 프롬프트: `i like`

```python
prompt_ids = [109, 270, 105]
```

프롬프트 끝에 공백이 없으므로 학습 문장의 `e ` 토큰과 달리 마지막 토큰은 105(e)이다.

| 코드             | 실제 첫 반복에서 하는 일    |
| ---------------- | --------------------------- |
| idx[:, -1:]      | 마지막 토큰 105 가져오기    |
| self(...)        | W[105]의 272개 logits 조회  |
| logits[:, -1, :] | [1, 1, 272] → [1, 272]      |
| softmax          | logits를 확률로 변환        |
| multinomial      | 확률에 따라 토큰 204 선택   |
| cat              | [109, 270, 105, 204]로 확장 |

실제 생성 과정의 앞부분:

```text
[109, 270, 105]
[109, 270, 105, 204]
[109, 270, 105, 204, 37]
[109, 270, 105, 204, 37, 65]
...
```

앞서 생성한 마지막 토큰을 다시 입력해 다음 토큰을 반복 생성하는 것을 **자기회귀 생성(Autoregressive Generation)**이라고 한다.

최초 3개 토큰 + 신규 20개 토큰 = 최종 23개 토큰이다. 오늘의 함수는 EOS가 나와도 정해진 횟수까지 생성한다.

마지막에 decode()로 텍스트를 얻는다.

```python
tokenizer.decode(generated[0].tolist(), errors="replace")
```

## 9. 실제 학습 결과와 한계

직접 CPU에서 실행한 결과(Pytorch 2.16.0+xpu, OMP/MKL 스레드 수 1):

| Step | Train Loss | Validation Loss |
| ---: | ---------: | --------------: |
|    0 |     5.6058 |               — |
|   20 |     3.6647 |          3.6645 |
|   50 |     1.4549 |          1.4588 |
|  100 |     0.7231 |          0.7719 |

- Shift, Shape, Gradient 유한성, 생성 길이 및 ID 범위 검사 통과.
- 단위 테스트 6/6 통과.
- XPU 학습 속도는 검증하지 않았다.

실제 생성 문장(제어문자는 이스케이프 표시):

```text
i like�!=\x18:you eat bananappl�ik1�an
```

Loss는 감소했지만 자연스러운 문장은 아니다. Bigram은 직전 토큰만 사용하며 학습 데이터가 작고, 샘플링으로 잘못된 UTF-8 바이트 조합도 생성할 수 있기 때문이다.

GPT는 앞선 여러 토큰의 문맥을 활용한다는 차이가 있다. 아직 Attention이나 Transformer는 구현하지 않았다.

## 10. 반드시 기억할 것

| 핵심                     | 역할                              |
| ------------------------ | --------------------------------- |
| Shift                    | 다음 토큰을 정답으로 만듦         |
| Embedding(V, V)          | 현재 토큰별 다음 토큰 점수 테이블 |
| Forward + Cross-entropy  | 예측 점수와 Loss 계산             |
| Backward + AdamW         | 점수 테이블을 학습                |
| Softmax + Sampling + Cat | 다음 토큰 반복 생성               |

**Day 05:** 텍스트를 어떻게 숫자로 표현할까?

**Day 06:** 그 숫자를 바탕으로 다음 숫자를 어떻게 예측하고 생성할까?
