# Day 05 — BPE 토크나이저 직접 구현

> **Byte-Level Byte Pair Encoding (BPE)**
>
> 학습 목표: 자주 등장하는 토큰 쌍을 병합해 효율적인 Vocabulary를 만들고, 학습한 규칙으로 문자열을 인코딩·디코딩한다.

## 1. 왜 BPE를 사용하는가?

Day 04에서는 문자 하나를 토큰 하나로 변환했다. 오늘은 자주 같이 등장하는 문자의 조합을 새로운 토큰으로 만들어 시퀀스 길이를 줄이는 방법을 배웠다.

| 방법 | 문자열 표현 예시 | 토큰 수 |
|---|---|---:|
| Character | a, b, a, b, a, b | 6 |
| BPE (병합 학습 후) | abab, ab | 2 |

원래 문자열의 내용은 그대로 유지된다. BPE는 신경망 가중치를 학습하는 것이 아니라 **데이터에서 반복되는 패턴의 병합 규칙을 학습**한다.

```mermaid
flowchart TD
    A["학습 문자열"] --> B["UTF-8 바이트 → ID"]
    B --> C["인접 토큰 쌍 빈도 계산"]
    C --> D["가장 빈번한 쌍 선택"]
    D --> E["새 ID 부여 및 병합"]
    E --> F{"종료 조건 충족?"}
    F -->|아니오| C
    F -->|예| G["병합 규칙 저장"]
    G --> H["Encode / Decode"]
```

## 2. UTF-8과 초기 Vocabulary

Byte-level BPE는 문자 자체가 아니라 UTF-8 바이트부터 시작한다. 바이트의 값은 0부터 255까지 총 256개이다.

```python
PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3

BYTE_OFFSET = 4
BASE_VOCAB_SIZE = 260
```

| ID | 의미 |
|---:|---|
| 0 | PAD — 길이 맞추기 |
| 1 | UNK — 알 수 없는 토큰 |
| 2 | BOS — 시퀀스 시작 |
| 3 | EOS — 시퀀스 종료 |
| 4~259 | 기본 바이트 256개 |
| 260 이상 | 학습으로 생성한 토큰 |

```
초기 Vocabulary = 특수 토큰 4개 + 바이트 256개 = 260개
```

### 문자열을 기본 토큰 ID로 변환

```python
def text_to_ids(text):
    return [
        byte + BYTE_OFFSET
        for byte in text.encode("utf-8")
    ]
```

| 문자열 | UTF-8 바이트 | 토큰 ID (+4) |
|---|---|---|
| a | [97] | [101] |
| b | [98] | [102] |
| 가 | [234, 176, 128] | [238, 180, 132] |

```python
text_to_ids("ababab")
# [101, 102, 101, 102, 101, 102]
```

모든 바이트를 초기 사전에 등록하므로 학습 데이터에 나오지 않은 정상적인 UTF-8 문자열도 표현할 수 있다. 한국어는 초기 바이트 수가 많을 수 있으며, 병합 학습을 통해 이를 줄일 수 있다.

## 3. Pair Frequency — 인접한 토큰 쌍의 빈도 계산

```python
from collections import Counter

def pair_frequencies(ids):
    counts = Counter()

    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])
        counts[pair] += 1

    return counts
```

입력: `[101, 102, 101, 102, 101, 102]`

| i | 현재 pair | ab 빈도 | ba 빈도 |
|---:|---|---:|---:|
| 0 | (101, 102) | 1 | 0 |
| 1 | (102, 101) | 1 | 1 |
| 2 | (101, 102) | 2 | 1 |
| 3 | (102, 101) | 2 | 2 |
| 4 | (101, 102) | 3 | 2 |

```python
counts = {
    (101, 102): 3,
    (102, 101): 2
}
```

- `Counter()`: 각 항목의 등장 횟수를 세는 객체. 없는 항목은 0으로 취급한다.
- `len(ids) - 1`: 마지막 토큰에는 오른쪽 이웃이 없으므로 제외한다.
- `counts[pair] += 1`: 해당 쌍의 등장 횟수를 1 증가시킨다.

## 4. 가장 빈번한 쌍 선택하기

```python
best_pair = min(
    counts,
    key=lambda pair: (-counts[pair], pair)
)
```

| Pair | Frequency | 비교할 값 |
|---|---:|---|
| (101, 102) | 3 | (-3, (101, 102)) |
| (102, 101) | 2 | (-2, (102, 101)) |

빈도의 부호를 바꾸면 `min()`으로 가장 큰 빈도를 고를 수 있다. 빈도가 같으면 숫자 쌍의 사전식 순서로 결정한다.

```python
best_pair = (101, 102)
```

같은 학습 데이터와 설정을 사용하면 항상 같은 병합 규칙이 나오도록 만드는 것을 **결정론(Determinism)**이라고 한다.

## 5. Merge — 두 토큰을 하나의 토큰으로 만들기

```python
def merge_pair(ids, pair, new_id):
    result = []
    i = 0

    while i < len(ids):
        if (
            i + 1 < len(ids)
            and (ids[i], ids[i + 1]) == pair
        ):
            result.append(new_id)
            i += 2
        else:
            result.append(ids[i])
            i += 1

    return result
```

실제 호출 예시:

```python
merge_pair(
    [101, 102, 101, 102, 101, 102],
    (101, 102),
    260
)
```

| 반복 | i | 확인한 쌍 | result |
|---:|---:|---|---|
| 1 | 0 | (101, 102) | [260] |
| 2 | 2 | (101, 102) | [260, 260] |
| 3 | 4 | (101, 102) | [260, 260, 260] |

- 병합 성공: 새로운 ID 추가 후 두 칸 이동.
- 병합 실패: 현재 ID를 그대로 추가 후 한 칸 이동.
- 왼쪽부터 겹치지 않게 병합한다. 예를 들어 [101, 101, 101]에서 (101, 101)을 260으로 병합하면 [260, 101]이 된다.

이제 260이라는 ID는 `ab`라는 바이트 조합을 나타낸다.

## 6. Train — 빈도 계산과 병합 반복

`train()`의 핵심 반복문은 다음과 같다. 입력 문자열마다 별도의 ID 리스트를 만든 뒤, 각 리스트의 인접 쌍 빈도를 합산한다.

```python
while BASE_VOCAB_SIZE + len(merges) < vocab_size:
    counts = Counter()

    for ids in sequences:
        counts.update(pair_frequencies(ids))

    if not counts:
        break

    best_pair = min(
        counts,
        key=lambda pair: (-counts[pair], pair)
    )

    if counts[best_pair] < 2:
        break

    new_id = BASE_VOCAB_SIZE + len(merges)

    sequences = [
        merge_pair(ids, best_pair, new_id)
        for ids in sequences
    ]

    merges.append(best_pair)
```

학습 데이터가 `["ababab"]`, 목표 Vocabulary 크기가 262일 때:

| 단계 | 현재 ID | 선택한 쌍 | 새 ID |
|---|---|---|---:|
| 초기 | [101, 102, 101, 102, 101, 102] | — | — |
| 첫 병합 | [260, 260, 260] | (101, 102) | 260 |
| 두 번째 병합 | [261, 260] | (260, 260) | 261 |

두 번째 단계의 (260, 260)은 인접 위치에서 2번 등장하지만, 실제 병합은 겹치지 않으므로 한 번 적용된다.

```text
a b a b a b  →  ab ab ab  →  abab ab
6 tokens         3 tokens      2 tokens
```

종료 조건:

- 설정한 Vocabulary 크기에 도달.
- 더 이상 병합할 인접 쌍이 없음.
- 가장 빈번한 쌍의 등장 횟수가 2회 미만.

따라서 최종 Vocabulary 크기는 설정한 값보다 작을 수도 있다.

## 7. Rank — 병합 규칙의 순서와 우선순위

| Rank | 병합 규칙 | 새 Token ID | 의미 |
|---:|---|---:|---|
| 0 | (101, 102) | 260 | ab |
| 1 | (260, 260) | 261 | abab |

```python
self.merge_ranks = {
    (101, 102): 0,
    (260, 260): 1
}
```

Rank는 병합 규칙이 학습된 순서이다. Rank가 작을수록 인코딩 시 먼저 적용된다.

| 용어 | 의미 |
|---|---|
| Frequency | 현재 학습 데이터에서 해당 쌍이 등장한 횟수 |
| Rank | 학습된 병합 규칙의 우선순위 |
| Token ID | 토큰 자체의 고유 번호 |

오늘 구현에서는 새로운 토큰의 ID를 아래처럼 부여했다.

$$
\text{new ID} = 260 + \text{rank}
$$

**학습할 때는 Frequency를 기준으로 병합하고, 인코딩할 때는 Rank를 기준으로 병합한다.**

## 8. Encode — 학습한 규칙을 새로운 문자열에 적용

```python
ids = text_to_ids(text)

while len(ids) >= 2:
    pairs = pair_frequencies(ids)

    candidates = [
        pair for pair in pairs
        if pair in self.merge_ranks
    ]

    if not candidates:
        break

    best_pair = min(
        candidates,
        key=lambda pair: self.merge_ranks[pair]
    )

    rank = self.merge_ranks[best_pair]
    new_id = BASE_VOCAB_SIZE + rank

    ids = merge_pair(ids, best_pair, new_id)
```

새로운 입력 `"abab"`의 흐름:

| 단계 | 의미 | ID |
|---|---|---|
| 초기 | a, b, a, b | [101, 102, 101, 102] |
| Rank 0 적용 | ab, ab | [260, 260] |
| Rank 1 적용 | abab | [261] |

`encode()`는 새로운 병합 규칙을 학습하지 않는다. 이미 학습한 사전에서 적용 가능한 규칙만 찾아 사용한다.

빈 문자열의 인코딩 결과는 기본적으로 `[]`이다. 특수 토큰을 추가하도록 설정했다면 BOS와 EOS가 붙는다.

## 9. Decode — ID를 원래 문자열로 복원

각 ID가 의미하는 바이트를 저장해 둔다.

```python
# 예시: 학습된 사전의 일부
id_to_bytes = {
    101: b"a",
    102: b"b",
    260: b"ab",
    261: b"abab"
}
```

디코딩의 핵심 코드(특수 토큰 및 오류 처리 생략):

```python
result = bytearray()

for token_id in ids:
    result.extend(self.id_to_bytes[token_id])

return result.decode("utf-8")
```

```text
[261, 260] → b"abab", b"ab" → b"ababab" → "ababab"
```

한글처럼 여러 바이트로 구성되는 문자가 있으므로 개별 토큰을 바로 UTF-8 문자열로 바꾸기보다 바이트를 모두 연결한 다음 디코딩한다.

`decode(encode(text)) == text`인지를 확인하는 것을 **Round-trip 테스트**라고 한다. 임의로 생성한 토큰 ID의 조합은 잘못된 UTF-8이 될 수도 있다.

## 10. Save / Load — 동일한 토큰 사전 유지

```python
tokenizer.save("tokenizer/bpe_vocab.json")
tokenizer = BPETokenizer.load("tokenizer/bpe_vocab.json")
```

저장 데이터 예시:

```json
{
    "merges": [
        [101, 102],
        [260, 260]
    ]
}
```

초기 260개 토큰은 고정되어 있고 병합 목록의 순서로 Rank와 새 ID를 복구할 수 있다.

GPT는 토큰 ID에 대응하는 임베딩을 학습하므로, 모델 학습 후에도 같은 토크나이저와 ID 체계를 유지해야 한다.

## 11. Day 04와 Day 05 비교 및 GPT와의 연결

| 비교 | Character Tokenizer | Byte-level BPE |
|---|---|---|
| 기본 단위 | Unicode 문자 | UTF-8 바이트 |
| 사전 구성 | 등장 문자 수집 | 기본 사전 + 반복 병합 |
| 미등록 문자 | UNK로 처리 | 기본 바이트로 표현 가능 |
| 학습 기준 | 문자 집합 | 인접 쌍의 빈도 |
| 토큰 수 | 문자 수에 비례 | 학습한 병합 규칙에 따라 감소 가능 |

Day 02의 텐서 shape와 연결하면:

$$
[B,T,C]
$$

- B: 배치 크기
- T: 토큰 수
- C: 임베딩 차원

배치 1개, 임베딩 차원 128을 가정한 예시:

| 항목 | Character | 학습된 BPE |
|---|---|---|
| 입력 | ababab | ababab |
| 토큰 수 | 6 | 2 |
| 임베딩 Shape | [1, 6, 128] | [1, 2, 128] |
| 일반적인 Self-Attention 점수 행렬 크기 (헤드당) | 6 × 6 | 2 × 2 |

토큰 수 감소는 Attention 계산량과 메모리 사용량을 줄이는 데 도움이 된다. 전체 GPT 학습 속도가 같은 비율로 증가한다는 뜻은 아니다.

오늘의 BPE는 학습용 단순 구현이다. 실제 서비스의 토크나이저는 별도의 사전 토큰화 등 추가 설계를 사용할 수 있으며, BPE가 언제나 문자 토크나이저보다 적은 토큰을 만드는 것은 아니다.

## 12. 코드 역할 요약

| 함수 | 역할 |
|---|---|
| text_to_ids() | 문자열 → UTF-8 바이트 기반 ID |
| pair_frequencies() | 인접 쌍 빈도 계산 |
| merge_pair() | 선택한 쌍을 하나의 ID로 병합 |
| train() | 빈도 계산, 선택, 병합 반복 |
| encode() | 기존 병합 규칙 적용 |
| decode() | ID를 바이트로 바꾼 후 문자열 복원 |
| save() / load() | 동일한 병합 규칙 유지 |

## 13. 실습 기록 및 복습

예정 산출물: `tokenizer/bpe.py`, `tests/test_bpe.py`, `tokenizer/bpe_vocab.json`.

프로젝트 루트에서 실행:

```powershell
python -m tokenizer.bpe
python -m unittest discover -s tests -p "test_bpe.py" -v
```

| 확인 항목 | 기대 결과 | 실제 결과 |
|---|---|---|
| Toy corpus 병합 | [261, 260] | 미확인 |
| 한국어/영어 Round-trip | 원문 복원 | 미확인 |
| 저장·복구 | 동일 ID | 미확인 |
| 결정론 | 같은 데이터와 설정에서 동일 규칙 | 미확인 |
| Vocabulary 제한 | 설정한 최대 크기 이하 | 미확인 |

위 결과는 설명을 위한 기대값이다. 실제 테스트 로그는 아직 제공되지 않았다.

### 복습 질문

1. UTF-8의 바이트가 256개인데 초기 Vocabulary 크기가 260인 이유는 무엇인가?
2. Frequency와 Rank의 차이는 무엇인가?
3. merge_pair()에서 병합이 성공하면 왜 i를 2 증가시키는가?

### 한 문장 요약

BPE는 반복해서 등장하는 바이트·토큰 쌍을 새로운 토큰으로 만들어 사전에 등록하고, 학습된 병합 순서를 이용해 문자열을 효율적인 토큰 ID 시퀀스로 변환한다.

