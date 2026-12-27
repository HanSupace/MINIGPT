# Day 04 — 문자 토크나이저

> **Character Tokenizer**
>
> 학습 목표: 텍스트를 신경망에 입력할 수 있도록 정수 ID로 바꾸고, 동일한 Vocabulary로 다시 원문을 복원한다.

## 1. 왜 Tokenizer가 필요한가?

Day 03까지의 신경망은 이미 숫자로 만들어진 입력을 사용했다. GPT는 텍스트를 처리해야 하므로 먼저 문자를 숫자로 변환하는 과정이 필요하다.

```mermaid
flowchart LR
    A["문장: 가나다"] --> B["Tokenizer"]
    B --> C["Token IDs: 5,6,7"]
    C --> D["향후: Embedding 및 GPT"]
```

- Token: 텍스트를 나눈 작은 단위.
- Token ID: 해당 단위를 식별하는 정수 번호.
- Vocabulary: 사용할 수 있는 토큰의 사전.

ID 자체에는 문자의 의미가 없다. 이후 임베딩이 이 ID를 특징 벡터로 변환한다. 오늘은 Tokenizer까지만 구현한다.

## 2. Vocabulary — 문자를 어떤 번호로 변환할 것인가?

학습 텍스트를 아래처럼 가정한다.

```python
text = "가나다 가"
chars = sorted(set(text))
# [' ', '가', '나', '다']
```

- set(): 중복 제거.
- sorted(): 정렬하여 같은 문자 집합에 항상 같은 순서 부여.
- enumerate(): 순서대로 ID 부여.

같은 문자에 항상 같은 ID를 부여하는 이유는 학습 당시의 입력 표현을 모델을 다시 사용할 때도 유지해야 하기 때문이다.

## 3. Special Tokens — 일반 문자 외 필요한 신호

| 토큰 | ID | 의미 |
|---|---:|---|
| `<pad>` | 0 | 시퀀스 길이 맞추기 |
| `<unk>` | 1 | 미등록 문자 |
| `<bos>` | 2 | 시퀀스 시작 |
| `<eos>` | 3 | 시퀀스 종료 |
| 공백 | 4 | 일반 문자 |
| 가 | 5 | 일반 문자 |
| 나 | 6 | 일반 문자 |
| 다 | 7 | 일반 문자 |

특수 토큰을 사전에 추가하고 일반 문자에 번호를 부여한다.

```python
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]
vocab = SPECIAL_TOKENS + chars
token_to_id = {token: i for i, token in enumerate(vocab)}
id_to_token = list(vocab)
```

PAD는 길이가 다른 시퀀스를 동일한 배치로 준비할 때 사용한다. 오늘은 PAD 토큰을 등록하고 실제 패딩 구현은 하지 않는다.

## 4. Encode — 한 문자씩 ID를 찾아 리스트에 저장

```python
def encode(self, text, add_special_tokens=False):
    ids = []
    for char in text:
        token_id = self.token_to_id.get(char, self.unk_id)
        ids.append(token_id)

    if add_special_tokens:
        ids = [self.bos_id] + ids + [self.eos_id]

    return ids
```

입력 "가나다"를 예로 들면:

| 반복 | 문자 | 찾은 ID | 현재 ids |
|---:|---|---:|---|
| 시작 | — | — | [] |
| 1 | 가 | 5 | [5] |
| 2 | 나 | 6 | [5,6] |
| 3 | 다 | 7 | [5,6,7] |

딕셔너리의 `get()`은 찾는 문자가 없을 때 지정된 기본값을 반환한다.

따라서 `encode("가라")`는 [5,1]이 된다. "라"가 Vocabulary에 없기 때문에 UNK로 처리한다.

BOS와 EOS를 추가하면 `encode("가나다", add_special_tokens=True)`는 [2,5,6,7,3]이 된다.

## 5. Decode — ID를 원래 문자로 되돌리기

```python
def decode(self, ids, skip_special_tokens=True):
    chars = []

    for token_id in ids:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Invalid token ID")

        if skip_special_tokens and token_id in (
            self.pad_id, self.bos_id, self.eos_id
        ):
            continue

        chars.append(self.id_to_token[token_id])

    return "".join(chars)
```

```text
Encode:  가나다 → [5, 6, 7]
Decode:  [5, 6, 7] → [가, 나, 다] → 가나다
```

- `id_to_token[token_id]`: ID에 해당하는 문자 찾기.
- `"".join(chars)`: 문자 리스트를 하나의 문자열로 연결.
- 기본 Decode에서는 PAD/BOS/EOS를 제외하고 UNK 표시는 남긴다.

등록된 문자에 대해 다음 조건이 성립해야 한다. 이것을 Round-trip이라고 한다.

```python
text = "가나다"
assert tokenizer.decode(tokenizer.encode(text)) == text
```

미등록 문자는 UNK가 원래 어느 문자인지 알 수 없으므로 완전한 복원이 불가능하다.

## 6. Python 클래스 — 왜 하나로 묶는가?

Vocabulary를 공유하는 Encode, Decode, 저장, 복원 기능을 하나의 CharTokenizer 객체에 묶으면 같은 사전을 계속 사용할 수 있다.

- class: 데이터와 함수를 하나의 구조로 묶는다.
- __init__(): 객체를 생성할 때 초기 상태를 설정한다.
- self: 생성한 객체 자신.
- @classmethod: 클래스에서 새 객체를 생성할 수 있는 함수에 사용.
- @property: 함수의 값을 일반 속성처럼 읽을 수 있게 한다.

```python
tokenizer = CharTokenizer.from_text("가나다 가")
print(tokenizer.vocab_size) # 8
```

## 7. Unicode — 한국어는 왜 주의해야 하는가?

Python은 문자를 Unicode로 표현한다.

```python
ord("가")    # 44032
chr(44032)  # "가"
```

Unicode 코드 포인트와 Token ID는 다른 번호다.

한글은 조합 형태와 분해 형태로 표현될 수 있다.

```python
import unicodedata

text = "한"
len(unicodedata.normalize("NFC", text)) # 1
len(unicodedata.normalize("NFD", text)) # 3
```

NFC는 가능한 문자를 조합하고 NFD는 문자 성분을 분해한다. 사람이 한 글자로 보는 것과 Python이 처리하는 코드 포인트의 수가 다를 수 있다.

오늘은 자동 정규화를 하지 않고 원본 문자 시퀀스를 그대로 처리한다. 정규화를 사용한다면 학습 입력과 이후 입력에 동일한 규칙을 적용해야 한다.

## 8. Vocabulary JSON 저장 및 복원

모델을 학습할 때 "가"가 ID 5였다면 다시 사용할 때도 ID 5여야 한다. 사전이 바뀌면 모델이 다른 의미의 입력을 받게 되기 때문이다.

```python
# 저장
data = {"vocab": self.id_to_token}
with Path(path).open("x", encoding="utf-8") as file:
    json.dump(data, file, ensure_ascii=False, indent=2)

# 복원 (load 클래스 메서드 내부)
with Path(path).open("r", encoding="utf-8") as file:
    data = json.load(file)
return cls(data["vocab"])
```

리스트 순서 자체가 ID를 결정하므로 불러올 때 다시 정렬하지 않는다. `"x"` 모드는 기존 사전 덮어쓰기를 방지한다.

## 9. GPT의 정답 데이터는 어떻게 만들어지는가?

Day 03에서 신경망을 학습할 때 정답 데이터가 필요하다는 것을 배웠다. GPT 사전학습에서는 원본 텍스트 자체가 다음 토큰에 대한 정답을 제공할 수 있다.

```python
tokens = [5, 6, 7, 4, 5]
x = tokens[:-1] # [5, 6, 7, 4]
y = tokens[1:]  # [6, 7, 4, 5]
```

| 입력 토큰 | 5 | 6 | 7 | 4 |
|---|---:|---:|---:|---:|
| 다음 토큰 정답 | 6 | 7 | 4 | 5 |

이러한 방식으로 GPT는 다음 토큰을 예측하도록 학습한다. 토크나이저는 이 학습을 준비하기 위한 첫 번째 부품이다.

## 10. 테스트와 복습

| 확인할 테스트 | 기대 결과 |
|---|---|
| Known text Round-trip | 원문 유지 |
| 동일한 문자 집합 | 동일 Vocabulary |
| Unknown 문자 | UNK |
| 빈 문자열 | 빈 리스트 또는 빈 문자열 |
| Special Tokens | 정상 추가 및 제거 |
| JSON 저장/복원 | ID 일치 |
| Unicode 및 공백 | 원문 유지 |
| 잘못된 ID | ValueError |

```powershell
python -m tokenizer.char
python -m unittest discover -s tests -p "test_char.py" -v
```

**복습 질문**

1. Token ID는 왜 문자의 의미를 직접 나타내지 않는가?
2. set()과 sorted()를 순서대로 사용하는 이유는?
3. Encode와 Decode의 동작을 "가나다" 예제로 설명할 수 있는가?
4. 사전을 저장하고 복원해야 하는 이유는?
5. UNK를 원래 문자로 복원할 수 없는 이유는?

> 실습 파일: `tokenizer/char.py`, `tests/test_char.py`  
> 실제 단위 테스트 결과는 아직 미확인이다.

