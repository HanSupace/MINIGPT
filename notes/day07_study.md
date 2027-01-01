# Day 07 — MiniGPT v0와 첫 생성

> **Context Language Model · Embedding · Baseline · Checkpoint**
>
> 목표: 다음 토큰을 예측할 때 직전 토큰뿐 아니라 그 앞의 토큰까지 참고하고, 학습한 모델을 저장·복원하여 다시 생성할 수 있게 만든다.

## 1. 왜 오늘의 모델이 필요한가?

Day 06의 Bigram은 현재 토큰 하나만 보고 다음 토큰을 예측한다.

예를 들어 (설명을 위해 단어 하나를 토큰 하나로 가정):

- 사과는 정말 **맛있다**.
- 음악은 정말 **아름답다**.

Bigram은 둘 다 현재 토큰이 '정말'이므로 동일한 logits를 반환한다. 앞에 사과가 있었는지, 음악이 있었는지 구분하지 못한다.

| 모델 | 다음 토큰을 예측할 때 참고하는 정보 |
|---|---|
| Bigram (Day 06) | 현재 토큰 하나 |
| Context Model (Day 07) | 직전 토큰 + 현재 토큰 |
| GPT (향후) | 허용된 여러 토큰의 문맥 |

$$
\text{Bigram: }P(x_{t+1}\mid x_t)
$$

$$
\text{Context Model: }P(x_{t+1}\mid x_{t-1},x_t)
$$

오늘은 Attention이나 Transformer 없이 두 토큰의 정보를 합치는 작은 모델을 만든다. 두 모델은 이후 Transformer의 효과를 비교하기 위한 **Baseline(기준 모델)**이다.

## 2. 전체 코드 흐름

```mermaid
flowchart TD
    A["텍스트: i like apples."] --> B["BPE: Token IDs"]
    B --> C["Shift: x와 y"]
    C --> D["Embedding: 현재 토큰 특징 벡터"]
    D --> E["직전 토큰의 특징 벡터 만들기"]
    E --> F["두 벡터 연결"]
    D --> F
    F --> G["Linear: Logits"]
    G --> H["Cross-entropy: Loss"]
    H --> I["Backward + AdamW: 가중치 수정"]
    I -->|반복 학습| D
    I -->|학습 종료| J["Greedy / Sampling 생성"]
    J --> K["Checkpoint 저장 및 복원"]
```

오늘 새롭게 바뀐 핵심은 **Embedding → 문맥 연결 → Linear**라는 Forward 구조와 **Checkpoint 저장·복원**이다. 토큰화, 정답 Shift, Loss, 역전파는 Day 02~06의 내용이다.

## 3. Embedding — 토큰을 특징 벡터로 표현하는 이유

Day 06에서는 `nn.Embedding(V, V)`를 사용하여 토큰 ID에 대응하는 행을 그대로 logits로 사용했다.

오늘은 다음과 같이 바꾼다.

```python
self.token_embedding = nn.Embedding(
    vocab_size, embed_dim
)

self.lm_head = nn.Linear(
    embed_dim * 2, vocab_size
)
```

| 항목 | Bigram | Context Model |
|---|---|---|
| Embedding 가중치 | [272, 272] | [272, 16] |
| 벡터 의미 | 바로 다음 토큰 점수 | 토큰의 학습 가능한 특징 |
| Linear 출력층 | 없음 | [272, 32] + bias [272] |
| 총 파라미터 | 73,984 | 13,328 |

Context Model의 파라미터 계산:

$$
272\times16+272\times32+272=13,328
$$

토큰 ID 자체는 고유 번호에 불과하다. Embedding은 각 ID를 학습 가능한 벡터로 바꾸어 여러 토큰의 정보를 계산에 활용할 수 있게 한다. 각 숫자의 의미를 사람이 직접 부여하는 것이 아니다.

## 4. 실제 코드가 문맥을 만드는 방법

파일: `models/baseline.py`

```python
current = self.token_embedding(idx)

previous = torch.cat(
    (
        torch.zeros_like(current[:, :1, :]),
        current[:, :-1, :]
    ),
    dim=1
)

context = torch.cat(
    (previous, current),
    dim=-1
)

logits = self.lm_head(context)
```

### ① current — 현재 토큰의 벡터 조회

작은 수치 예시 (이하 임베딩과 Linear 가중치는 손계산을 위한 가상의 값):

| ID | 토큰 | Embedding (C=2) |
|---:|---|---|
| 0 | 사과는 | [1, 0] |
| 1 | 음악은 | [0, 1] |
| 2 | 정말 | [1, 1] |
| 3 | 맛있다 | [0.8, 0.2] |
| 4 | 아름답다 | [0.2, 0.8] |

```python
idx = [[0, 2, 3]]
```

```text
current =
[
  [ [1, 0], [1, 1], [0.8, 0.2] ]
]
shape: [1, 3, 2]
```

### ② previous — 이전 토큰 벡터를 한 칸 이동

```python
current[:, :-1, :]
# 마지막 위치를 제외: [[ [1, 0], [1, 1] ]]

torch.zeros_like(current[:, :1, :])
# 맨 앞에 넣을 0 벡터: [[ [0, 0] ]]
```

두 텐서를 시퀀스 방향(dim=1)으로 연결한다.

```text
current:  [ [1, 0], [1, 1], [0.8, 0.2] ]
previous: [ [0, 0], [1, 0], [1,   1  ] ]
```

첫 번째 위치에는 Window 내부에서 이전 토큰이 없으므로 0 벡터를 사용한다.

### ③ context — 두 벡터를 연결

```python
context = torch.cat(
    (previous, current),
    dim=-1
)
```

| 위치 | previous | current | context |
|---:|---|---|---|
| 0 | [0, 0] | [1, 0] | [0, 0, 1, 0] |
| 1 | [1, 0] | [1, 1] | [1, 0, 1, 1] |
| 2 | [1, 1] | [0.8, 0.2] | [1, 1, 0.8, 0.2] |

Shape: [1, 3, 2] 두 개를 연결하여 [1, 3, 4]를 만든다.

이제 현재 토큰이 같더라도 직전 토큰이 달라지면 context 벡터가 달라진다.

```text
사과는 + 정말 = [1, 0, 1, 1]
음악은 + 정말 = [0, 1, 1, 1]
```

## 5. Linear — 문맥을 다음 토큰 점수로 바꾸기

```python
logits = self.lm_head(context)
```

Day 03에서 배운 선형 연산이다.

$$
Z=HW^T+b
$$

- H: 두 토큰의 연결 벡터 (2C)
- W: 출력층의 학습 가중치 [V, 2C]
- b: bias [V]
- Z: 다음 토큰의 logits [V]

작은 손계산 예시: V=5, C=2, bias는 0이라고 가정한다.

| 다음 토큰 후보 | Linear 가중치 행 |
|---|---|
| 사과는 | [0, 0, 0, 0] |
| 음악은 | [0, 0, 0, 0] |
| 정말 | [0, 0, 0, 0] |
| 맛있다 | [3, 0, 1, 0] |
| 아름답다 | [0, 3, 1, 0] |

'사과는 정말'의 context [1, 0, 1, 1]을 입력하면:

```text
맛있다 점수   = 1×3 + 0×0 + 1×1 + 1×0 = 4
아름답다 점수 = 1×0 + 0×3 + 1×1 + 1×0 = 1
logits = [0, 0, 0, 4, 1]
```

반대로 '음악은 정말'의 context [0, 1, 1, 1]을 입력하면:

```text
맛있다 점수   = 0×3 + 1×0 + 1×1 + 1×0 = 1
아름답다 점수 = 0×0 + 1×3 + 1×1 + 1×0 = 4
logits = [0, 0, 0, 1, 4]
```

같은 현재 토큰 '정말'이지만 문맥이 달라지자 logits도 달라졌다. 이 예시의 최대 점수 후보는 Softmax 이후 약 90.52%의 확률을 가진다.

실제 모델에서는 Embedding과 Linear 가중치를 사람이 지정하지 않고 Loss와 역전파로 학습한다. 오늘의 구조는 두 토큰의 선형적인 기여를 합하는 단순 모델이며, 문맥 전체의 복잡한 상호작용을 학습하는 Attention은 아직 없다.

## 6. 실제 프로젝트의 Tensor Shape

Day 06과 동일한 BPE, 데이터 분할 및 Window 구성 사용.

| 단계 | 실제 Shape |
|---|---|
| 입력 토큰 IDs x | [45, 4] |
| 정답 y | [45, 4] |
| current Embedding | [45, 4, 16] |
| previous Embedding | [45, 4, 16] |
| context 연결 | [45, 4, 32] |
| Linear 출력 logits | [45, 4, 272] |
| Loss 계산용 logits | [180, 272] |
| Loss 계산용 정답 | [180] |

B=45는 Batch(Window 수), T=4는 Window의 토큰 수, C=16은 Embedding 차원, V=272는 Vocabulary 크기이다.

미래 토큰을 참고하지 않고 현재·직전 토큰만 사용하므로 **Causal** 구조이다. 서로 다른 문서 또는 Window 앞부분의 보이지 않는 이전 토큰은 사용하지 않는다.

## 7. 실제 학습에서 가중치는 어떻게 수정되는가?

```python
B, T, V = logits.shape

loss = F.cross_entropy(
    logits.reshape(B * T, V),
    targets.reshape(B * T)
)
```

Day 06과 동일하게 다음 토큰을 정답으로 삼는다. 정답 확률이 낮으면 Loss가 높아지고, 학습으로 정답 확률이 높아지도록 수정한다.

```python
optimizer.zero_grad()
_, loss = model(x_train, y_train)
loss.backward()
optimizer.step()
```

Bigram은 점수 테이블만 학습했지만 오늘은 Embedding의 특징 벡터와 Linear 출력층을 함께 학습한다. 여러 문장의 gradient가 하나의 모델에 공유되어 반영된다.

검증 데이터는 가중치 수정에 사용하지 않고 Loss만 평가한다.

## 8. 생성 — Greedy와 Sampling

학습된 Checkpoint에서 실제 프롬프트 `"i like "`를 인코딩한 결과:

```text
[109, 270, 265]
109 = i
270 =  lik
265 = e + 공백
```

```python
logits, _ = model(idx[:, -2:])
logits = logits[:, -1, :]
```

마지막 두 토큰 [270, 265]만 참고하여 다음 토큰의 272개 logits를 구한다. Bigram은 이 중 마지막 토큰의 정보만으로 예측한다.

실제 저장된 Context 모델의 상위 예측 확률:

| 다음 토큰 | ID | 확률 |
|---|---:|---:|
| a | 101 | 49.95% |
| p | 116 | 25.07% |
| b | 102 | 24.98% |

여기서 다음 토큰을 선택하는 두 방법이 있다.

### Greedy

```python
idx_next = torch.argmax(
    logits, dim=-1, keepdim=True
)
```

항상 가장 높은 점수인 101(a)을 선택한다.

### Sampling

```python
probs = F.softmax(logits, dim=-1)

idx_next = torch.multinomial(
    probs.cpu(), num_samples=1, generator=rng
).to(idx.device)
```

확률에 비례하여 선택한다. a뿐 아니라 p나 b가 선택될 수도 있다. Seed를 고정하면 같은 확률과 실행 조건에서 결과를 비교하기 쉽다.

### 자기회귀 반복

```python
idx = torch.cat((idx, idx_next), dim=1)
```

새로 생성한 토큰을 기존 시퀀스 뒤에 붙이고, 그 시퀀스의 마지막 두 토큰을 다시 모델에 넣는다. 지정한 20회 반복 뒤 전체 길이는 3 + 20 = 23개 토큰이며, 마지막에 decode()로 문자열로 복원한다.

## 9. Checkpoint — 학습한 가중치를 왜 저장하는가?

Checkpoint가 없으면 프로그램을 종료한 뒤 학습된 가중치를 다시 사용할 수 없다.

```python
checkpoint = {
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "config": config,
    "tokenizer_merges": tokenizer.merges,
    "step": STEPS,
    # 실제 코드에는 train/validation 문장과 버전 정보도 저장
}

torch.save(checkpoint, file)
```

| 저장 항목 | 필요한 이유 |
|---|---|
| model_state | 학습한 Embedding/Linear 가중치 보존 |
| optimizer_state | AdamW의 과거 gradient 관련 상태 보존 |
| config | Vocabulary, Embedding 차원, 모델 종류 등 동일한 구조 생성 |
| tokenizer_merges | 원래의 토큰 ID 체계 유지 |
| step, seed, 데이터 정보 | 실험 조건 기록 |

복원 과정은 가중치를 새로 학습하는 것이 아니다.

```python
checkpoint = torch.load(
    path, map_location="cpu", weights_only=True
)

model = build_model(checkpoint["config"]).to(device)

model.load_state_dict(checkpoint["model_state"])
model.eval()
```

같은 구조의 빈 모델을 생성하고 학습된 가중치를 덮어 넣는다. 저장된 토크나이저와 Optimizer 상태도 원래 설정대로 복원한다.

### 복원 검증

```python
with torch.no_grad():
    before_logits, _ = model(x_val)
    after_logits, _ = restored(x_val)

torch.testing.assert_close(
    before_logits, after_logits,
    rtol=1e-5, atol=1e-6
)
```

동일한 입력에 대해 복원 전후 logits가 일치해야 한다. `eval()`은 평가 모드, `no_grad()`는 gradient 계산을 하지 않는 모드이다.

Seed만으로 모든 장치와 라이브러리 버전 간의 완벽한 재현성이 보장되지는 않는다. 정확한 학습 재개를 위해서는 필요에 따라 RNG 상태도 별도로 저장해야 한다.

## 10. 실제 실험 결과 (저장된 모델 재평가)

사용자가 만든 기존 Checkpoint 두 개를 수정하지 않고 CPU로 불러와 평가했다. 새로 학습한 결과가 아니라 저장된 Step 100 가중치의 재평가 결과이다.

- PyTorch: 2.16.0+xpu
- 평가 장치: CPU (스레드 1)
- BPE Vocabulary: 272
- Train Window: 45개 / Validation Window: 17개
- Block size: 4 / Embedding: 16 / 학습률: 0.05
- 학습 Step: 100 / Seed: 42 / Sampling Seed: 123

| 모델 | Parameters | Train Loss | Validation Loss |
|---|---:|---:|---:|
| Bigram | 73,984 | 0.7231 | 0.7719 |
| Context | 13,328 | 0.2873 | 0.5190 |

Context 모델의 Validation Loss는 이번 실험에서 약 32.8% 낮았다. 단, 데이터 규모가 작고 모델 초기화와 파라미터 수 역시 다르므로 문맥 확장의 효과만 따로 측정한 실험은 아니다.

실제 생성 프롬프트: `"i like "` (끝에 공백 있음).

| 모델 | Greedy |
|---|---|
| Bigram | `i like aples.` |
| Context | `i like apples. eat pears. eat pears. eat ` |

| 모델 | Sampling |
|---|---|
| Bigram | `i like aples. l4�#\n؉B\x05�iks(�` |
| Context | `i like apples. like bananas.i eat app` |

제어 문자는 읽기 쉽게 이스케이프 표기했다. Bigram의 문자열이 짧게 보이는 것은 EOS 등 특수 토큰이 Decode에서 생략될 수 있기 때문이며, 두 모델 모두 총 23개 토큰을 생성했다.

### 검증 결과

- 기존 checkpoints/v0/bigram.pt 및 context.pt 복원: 성공.
- 각각 두 번 독립적으로 로드해 같은 검증 입력 사용: logits 최대 차이 0.0.
- 동일 Seed로 재생성한 Greedy 및 Sampling ID 비교: 두 모델 모두 일치.
- Day 07 단위 테스트: 4/4 PASS.
- 원래 학습 직후의 메모리상 logits는 이번 재평가에서 확인할 수 없어 저장 직전과의 직접 비교는 하지 않았다. 학습 스크립트에 해당 검사 코드가 포함되어 있다.
- XPU 학습 속도 및 장치별 재현성: 이번 실행에서는 검증하지 않음.

## 11. 반드시 기억해야 할 코드

| 코드 | 하는 일 |
|---|---|
| nn.Embedding(V, C) | 토큰을 학습 가능한 C차원 특징으로 변환 |
| current[:, :-1, :] | 마지막 토큰을 제외하여 이전 위치 만들기 |
| torch.cat((zero, current[:, :-1, :]), dim=1) | 직전 토큰 벡터 구성 |
| torch.cat((previous, current), dim=-1) | 두 토큰 정보를 연결 |
| nn.Linear(2*C, V) | 문맥 특징에서 다음 토큰 logits 생성 |
| cross_entropy / backward / step | 예측 오류를 줄이는 방향으로 학습 |
| argmax / multinomial | Greedy / Sampling 방식으로 다음 토큰 선택 |
| state_dict / torch.save / load_state_dict | 가중치 저장 및 복원 |

### 복습 질문

1. Bigram은 왜 '사과는 정말'과 '음악은 정말'의 마지막 위치 logits가 같을까?
2. [B,T,C]에서 직전 토큰과 현재 토큰의 특징을 연결하면 왜 [B,T,2C]가 될까?
3. Embedding과 Linear는 각각 어떤 역할을 하는가?
4. Greedy와 Sampling의 차이는 무엇인가?
5. Checkpoint에 가중치뿐 아니라 토크나이저와 모델 설정도 저장하는 이유는?

### 한 문장 요약

Day 06에서는 현재 토큰의 점수 테이블로 다음 토큰을 예측했고, Day 07에서는 토큰을 특징 벡터로 표현해 직전 문맥과 연결하고 Linear로 다음 토큰을 예측하며, 학습한 모델을 Checkpoint에 저장해 재사용할 수 있게 만들었다.

