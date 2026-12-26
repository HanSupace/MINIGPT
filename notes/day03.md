Day 03 — 신경망 학습과 역전파

- 학습 날짜: 2026-12-26
- 실습 파일: scripts/day03_nn.py
- 실험 기록: experiments/day03_loss.csv
- 학습 목표: 신경망이 예측하고, 손실을 계산하고, 가중치를 수정하는 과정을 이해한다.

1. 신경망은 무엇을 학습하는가?
   신경망은 입력 데이터와 정답 사이의 관계를 학습한다. 학습의 목적은 학습에 쓰지 않은 새로운 데이터에도 적절한 결과를 예측하는 것이다. 학습으로 얻는 것은 조정된 가중치(Weight)와 편향(Bias), 즉 모델의 파라미터다.

오늘의 실습은 2차원 좌표를 클래스 0 또는 클래스 1로 분류하는 문제다. 두 좌표의 부호가 같은 영역은 클래스 0, 다른 영역은 클래스 1로 설정했다. 이 패턴을 학습한 모델은 처음 보는 좌표도 분류하도록 훈련한다. 2. Linear — 선형 변환
공식: Y = X @ W + b

- X: 입력 데이터
- W: 가중치(학습 대상)
- b: 편향(학습 대상)
- Y: 선형 변환 결과
- @: 행렬곱, + b: Broadcasting을 이용한 편향 덧셈
  예: 입력 2, 가중치 3, 편향 1이면 출력은 2 × 3 + 1 = 7이다.

오늘의 모델은 다음과 같이 구성했다.
파라미터 Shape 원소 수
W1 (2, 16) 32
b1 (16,) 16
W2 (16, 2) 32
b2 (2,) 2
합계 82 3. Activation — 활성화 함수
선형 변환만 여러 번 반복하면 복잡한 비선형 관계를 표현하기 어렵다. 활성화 함수는 신경망에 비선형성을 부여한다.

ReLU: max(0, x) — 음수는 0으로, 양수는 그대로 유지한다.
x = torch.tensor([-3.0, -1.0, 0.0, 2.0, 5.0])
y = torch.clamp(x, min=0)

# 결과: tensor([0., 0., 0., 2., 5.])

4. Forward와 Logits
   Forward는 현재 가중치로 예측값을 계산하는 과정이다. Logits는 모델이 출력한 정규화되지 않은 예측 점수다. 확률이 아니므로 음수일 수도 있고, 합이 1일 필요도 없다.
   def forward(x, params):
   w1, b1, w2, b2 = params
   z = x @ w1 + b1 # 특징 변환
   h = torch.clamp(z, min=0)
   logits = h @ w2 + b2 # 최종 예측 점수
   return logits
   연산 Shape (학습 데이터 192개 기준)
   입력 x (192, 2)
   첫 번째 Linear (192, 16)
   ReLU (192, 16)
   마지막 Linear / Logits (192, 2)
   Softmax를 적용하면 logits가 합이 1인 확률로 변환된다. 예를 들어 logits [2.0, 1.0]은 약 [0.7311, 0.2689]의 확률이 된다.

모든 Linear의 출력이 logits인 것은 아니다. 중간 Linear는 특징을 변환하고, 마지막 Linear는 분류 또는 토큰 후보의 예측 점수를 출력한다. 5. Cross-entropy — 잘못 예측한 정도 평가
정답 클래스의 예측 확률을 p라고 하면 Cross-entropy Loss는 -ln(p)이다. 정답 확률이 높아질수록 손실이 작아진다.
정답 확률 Loss (근삿값)
10% 2.3026
50% 0.6931
85% 0.1625
직접 작성한 함수
def cross_entropy(logits, targets):
rows = torch.arange(
logits.shape[0],
device=logits.device
)
correct_logits = logits[rows, targets]
log_sum = torch.logsumexp(logits, dim=1)
loss = (log_sum - correct_logits).mean()
return loss
두 데이터로 계산해 보기
logits = torch.tensor([[2.0, 1.0], [0.5, 3.0]])
targets = torch.tensor([0, 1])
단계 결과 (근삿값) 의미
rows [0, 1] 데이터 번호
correct_logits [2.0, 3.0] 각 데이터의 정답 클래스 점수
log_sum [2.3133, 3.0789] 모든 클래스 점수에 대해 log(sum(exp(z))) 계산
log_sum - correct_logits [0.3133, 0.0789] 데이터별 Loss
.mean() 0.1961 평균 Loss
정답의 점수뿐 아니라 다른 클래스 점수도 비교해야 한다. 정답 logit이 같아도 오답 logit이 더 높으면 실제 정답 확률은 낮아지기 때문이다.

공식은 log(sum(exp(logits))) - correct_logit이며, -ln(정답의 Softmax 확률)과 같다. torch.logsumexp는 이 계산을 수치적으로 안정적인 방식으로 수행한다.

주의: torch.nn.CrossEntropyLoss에는 Softmax를 적용하지 않은 logits를 직접 전달한다. Cross-entropy는 가중치를 직접 수정하는 함수가 아니라 학습 목표인 Loss를 계산하는 함수다. 6. Backward, Zero grad, AdamW

- requires_grad=True: 해당 텐서를 미분 대상으로 설정한다.
- loss.backward(): 각 파라미터에 대한 Loss의 기울기를 계산한다. 가중치는 아직 수정되지 않는다.
- optimizer.zero_grad(): 이전 기울기를 초기화한다. 가중치를 0으로 만드는 것이 아니다.
- optimizer.step(): 기울기를 이용해 실제 파라미터를 수정한다.
  AdamW는 과거의 기울기 평균과 크기 정보를 활용하고, weight decay를 기울기 기반 업데이트와 분리해 적용하는 최적화 알고리즘이다. lr은 학습률로, 업데이트 크기를 조절한다.

7.  핵심 학습 루프
    def train_step(x, y, params, optimizer):
    logits = forward(x, params)
    loss = cross_entropy(logits, y)
    assert torch.isfinite(loss).item()
    optimizer.zero_grad()
    loss.backward()

        for p in params:
            assert p.grad is not None
            assert torch.isfinite(p.grad).all().item()

        optimizer.step()
        return loss.item()

    코드 변화하는 값
    forward() 예측 점수
    cross_entropy() Loss
    zero_grad() 이전 gradient 초기화
    backward() 새로운 gradient
    step() 실제 가중치와 편향
    작은 수치 예제
    입력 1, 정답 클래스 1, 초기 가중치 [0.0, 0.0]인 단순한 이진 분류기를 가정한다.

1.  Forward: logits [0.0, 0.0], 각 클래스 확률 50%
1.  Cross-entropy: Loss 약 0.6931
1.  Zero grad: 이전 미분값 초기화
1.  Backward: gradient [0.5, -0.5] 계산
1.  AdamW step: 학습률 0.03일 때 첫 업데이트로 가중치 약 [-0.03, 0.03]
1.  다시 Forward: 정답 클래스 확률 약 51.5%, Loss 약 0.6636
    위 수치는 실제 실험값이 아니라 학습 원리를 설명하기 위한 단순 모델의 계산 예시다. return loss.item()은 업데이트 이전에 계산한 Loss를 반환하므로 업데이트 이후 Loss는 다시 평가해야 한다.
1.  Batch, Epoch, Train / Validation

- Batch: 한 번에 처리하는 데이터 묶음.
- Epoch: 전체 학습 데이터를 한 번 학습하는 단위.
- 오늘은 합성 데이터 256개를 Train 192개와 Validation 64개로 분리했다.
- 학습 루프는 전체 학습 데이터 192개의 Loss를 평균하여 한 번의 역전파와 파라미터 업데이트를 수행한다(전체 배치 학습).
- 검증은 처음 보는 데이터의 예측 성능을 확인하는 과정이다. 검증 중에는 파라미터를 수정하지 않는다.
- torch.no_grad()는 평가 시 미분 추적을 비활성화한다.
- Tiny batch overfit: 소량 데이터 8개를 의도적으로 학습해 학습 루프가 정상적으로 작동하는지 확인하는 테스트. 이것만으로 일반화 성능을 보장하지 않는다.

9. GPT와의 연결 (예고)
   GPT도 다음 토큰을 예측하고 평균 Cross-entropy를 줄이도록 학습한다.

텍스트 → 토큰 → 임베딩 [B,T,C] → Transformer → 마지막 Linear → logits [B,T,V] → Loss → Backward → AdamW

- B: 배치 크기, T: 토큰 개수, C: 특징 벡터 크기, V: 어휘 크기.
- 마지막 Linear는 각 토큰 위치의 특징 벡터를 어휘 후보별 점수로 변환한다.
- Transformer, Attention, 토크나이저와 임베딩의 내부 구현은 아직 학습하지 않았다.

10. 실험 기록 및 오류

- 학습 코드 실행 과정에서 이미 존재하는 day03_loss.csv에 open("x")를 시도하여 FileExistsError가 발생했다.
- "x": 기존 파일이 있으면 오류. "w": 기존 내용을 덮어쓴다. 기존 결과를 보존하려면 타임스탬프가 포함된 새 파일명을 사용한다.
- 해당 오류 이후 최종 재실행 및 테스트 통과 여부는 아직 확인되지 않았다.
  항목 실제 결과
  초기 Train Loss 미확인
  최종 Train Loss 미확인
  최종 Validation Loss 미확인
  Validation Accuracy 미확인
  Tiny batch overfit 미확인
  Gradient 유한성 미확인
  Git 커밋 미확인

11. 복습 핵심
1. Logits: AI의 예측 점수.
1. Cross-entropy: 정답을 얼마나 잘 예측했는지 평가하는 손실 함수.
1. Backward: 손실을 줄이는 방향을 알기 위해 기울기 계산.
1. AdamW: 실제 가중치 수정.
1. 전체 학습의 목적: 새로운 입력에도 적절하게 예측할 수 있는 파라미터 학습.
   모든 보조 코드와 AdamW의 수식을 외울 필요는 없다. Forward → Loss → Zero grad → Backward → Step의 흐름과 각 단계에서 무엇이 변하는지는 반드시 이해하자.
   공식 참고 자료

- PyTorch — CrossEntropyLoss
- PyTorch — AdamW
- PyTorch — Autograd
