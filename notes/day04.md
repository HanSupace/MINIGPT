Day 04 — 문자 Tokenizer (Character Tokenizer)

- 날짜: 2026-12-27
- 학습 목표: 텍스트를 문자 단위의 Token ID로 변환하고 다시 복원하기
- 실습 파일: tokenizer/char.py, tests/test_char.py
- 실행 환경: Python, CPU (PyTorch나 GPU가 필요하지 않음)

1. Tokenizer란?
   Tokenizer(토크나이저)는 텍스트를 작은 단위로 나누고 각 토큰을 정수 ID로 변환하는 도구다. 신경망은 텍스트 자체 대신 숫자로 표현된 데이터를 처리한다.

- Token: 텍스트를 나눈 단위
- Token ID: 토큰에 할당된 고유 정수 번호
- Vocabulary: 사용할 수 있는 토큰의 사전
  예를 들어 학습 텍스트가 "가나다 가"일 때:
  문자 분리: 가, 나, 다, 공백, 가
  중복 제거 및 정렬: 공백, 가, 나, 다
  Token ID 변환: [5, 6, 7, 4, 5]
  ID 숫자 자체에는 문자의 의미나 크기 관계가 없다. ID는 어휘 사전에서 해당 토큰을 찾기 위한 번호다.

2. Vocabulary 생성
   text = "가나다 가"
   chars = sorted(set(text))

# [' ', '가', '나', '다']

- set(): 중복된 문자를 제거한다.
- sorted(): Unicode 코드 포인트 순서로 정렬한다.
- enumerate(): 각 토큰에 순서대로 번호를 부여한다.
  특수 토큰을 항상 앞에 배치하고 나머지를 정렬하면, 동일한 문자 집합에 대해서 항상 같은 ID를 얻는다. 이를 결정론적 Vocabulary라고 한다.
  Token ID
  <pad> 0
  <unk> 1
  <bos> 2
  <eos> 3
  공백 4
  가 5
  나 6
  다 7
  token_to_id = {token: i for i, token in enumerate(vocab)}
  id_to_token = list(vocab)
- token_to_id: 문자에서 ID를 찾는 딕셔너리
- id_to_token: ID를 인덱스로 사용하여 문자를 찾는 리스트
- vocab_size: 전체 토큰 개수 (특수 토큰 포함)

3.  Special Tokens
    Token 역할
    <pad> 서로 길이가 다른 시퀀스의 길이를 맞추기 위한 패딩
    <unk> 사전에 등록되지 않은 문자를 표시
    <bos> 시퀀스 시작 표시
    <eos> 시퀀스 종료 표시
    예시:
    가나다 → [2, 5, 6, 7, 3] (BOS/EOS 추가)
    가라 → [5, 1] (미등록 문자 '라'는 UNK)
    UNK로 변환된 문자는 원래 어떤 문자였는지 복원할 수 없다. 오늘은 PAD를 등록하지만 실제 배치 패딩은 구현하지 않는다.
4.  Encode — 문자에서 숫자로
    def encode(self, text, add_special_tokens=False):
    ids = []

        for char in text:
            token_id = self.token_to_id.get(char, self.unk_id)
            ids.append(token_id)

        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]

        return ids

    실행 예시
    입력: "가나다"
    단계 현재 문자 ids
    시작 — []
    1 가 [5]
    2 나 [5, 6]
    3 다 [5, 6, 7]
    dict.get(key, default)는 키가 없으면 기본값을 반환하므로, 미등록 문자에 UNK ID를 부여할 수 있다.

add_special_tokens=True이면 앞에 BOS, 뒤에 EOS를 추가한다. 5. Decode — 숫자에서 문자로
def decode(self, ids, skip_special_tokens=True):
chars = []

    for token_id in ids:
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Invalid token ID")

        if skip_special_tokens and token_id in (
            self.pad_id, self.bos_id, self.eos_id
        ):
            continue

        token = self.id_to_token[token_id]
        chars.append(token)

    return "".join(chars)

입력 ID [5, 6, 7]을 하나씩 사전에서 찾아 ["가", "나", "다"]로 만든 후, "".join(chars)로 연결한다.

기본 설정에서는 PAD, BOS, EOS를 제거하지만 UNK는 복원할 수 없는 문자임을 표시하기 위해 남긴다. 존재하지 않는 ID는 ValueError를 발생시킨다.
Round-trip
등록된 문자만 사용했다면 Encode한 뒤 Decode했을 때 원본이 복원되어야 한다.
text = "가 나다"
assert tokenizer.decode(tokenizer.encode(text)) == text 6. Python 클래스 문법

- class CharTokenizer: 관련 데이터와 함수를 하나의 객체로 묶는다.
- **init**(): 객체 생성 시 Vocabulary와 특수 토큰 ID를 초기화한다.
- self: 현재 토크나이저 객체 자신을 의미한다.
- @classmethod: 클래스에서 새 객체를 생성하는 인터페이스로 사용한다.
- @property: vocab_size 등의 함수를 속성처럼 읽을 수 있게 한다.
  @classmethod
  def from_text(cls, text):
  chars = sorted(set(text))
  vocab = SPECIAL_TOKENS + chars
  return cls(vocab)
  사용 예시:
  from tokenizer.char import CharTokenizer

tokenizer = CharTokenizer.from_text("가나다 가")
print(tokenizer.vocab_size) # 8
print(tokenizer.encode("가나다")) # [5, 6, 7]
print(tokenizer.decode([5, 6, 7])) # 가나다 7. Unicode와 한국어
Python 문자열은 Unicode 코드 포인트 단위로 처리된다.
ord("가") # 44032: Unicode 코드 포인트
chr(44032) # "가"
Unicode 번호와 토크나이저가 할당하는 Token ID는 서로 다른 개념이다.

한글도 겉보기에는 동일하지만 내부 표현이 달라질 수 있다.
import unicodedata

text = "한"
nfc = unicodedata.normalize("NFC", text)
nfd = unicodedata.normalize("NFD", text)

print(len(nfc)) # 1
print(len(nfd)) # 3

- NFC: 가능한 문자를 조합된 형태로 표현
- NFD: 문자를 정준 분해된 형태로 표현
  오늘 구현에서는 자동 정규화 없이 원본의 코드 포인트를 처리한다. 따라서 문자 단위 토큰은 사람이 화면에서 한 글자로 인식하는 단위와 항상 같지는 않다. 이후 정규화를 도입하면 학습 텍스트와 입력 텍스트에 같은 규칙을 적용해야 한다.

8. Vocabulary JSON 저장 및 복원
   모델이 학습할 때 사용한 토큰 ID를 나중에도 유지해야 하므로 Vocabulary를 저장한다.

# CharTokenizer 클래스 내부 메서드

def save(self, path):
data = {"vocab": self.id_to_token}
with Path(path).open("x", encoding="utf-8") as file:
json.dump(data, file, ensure_ascii=False, indent=2)

@classmethod
def load(cls, path):
with Path(path).open("r", encoding="utf-8") as file:
data = json.load(file)
return cls(data["vocab"])
사용 시 파일 상단에 import json과 from pathlib import Path가 필요하다.

- ensure_ascii=False: 한글을 읽기 쉬운 형태로 저장한다.
- JSON 리스트의 순서가 토큰 ID를 결정한다.
- 불러올 때 기존 순서를 유지하고 다시 정렬하지 않는다.
- "x" 모드는 기존 파일을 덮어쓰지 않는다. 기존 파일이 있다면 새 파일명을 사용한다.

9. GPT 학습과의 연결
   텍스트 → Tokenizer → Token ID → 임베딩
   → Transformer → Logits → Cross-entropy
   → Backward → AdamW
   예를 들어 토큰 시퀀스 [5, 6, 7, 4, 5]가 있다면:
   tokens = [5, 6, 7, 4, 5]
   x = tokens[:-1]
   y = tokens[1:]

# x: [5, 6, 7, 4]

# y: [6, 7, 4, 5]

원본 텍스트로부터 다음 토큰의 정답을 자동으로 만들 수 있다. GPT는 이 다음 토큰을 예측하고 Cross-entropy Loss를 줄이도록 학습한다.

오늘의 출력은 정수 ID 리스트이며 실제 임베딩, Transformer 구현과 배치 텐서 생성은 다음 학습 단계에서 다룬다. 10. 문자 토크나이저의 장단점

- 장점: 구현이 단순하고 등록된 문자를 정확하게 복원하기 쉽다.
- 단점: 문장이 많은 토큰으로 나뉠 수 있고 미등록 문자 정보가 손실된다.
- 실제 LLM에서는 서브워드 또는 바이트 기반 등 다양한 토큰화 방식을 사용한다.

11. 단위 테스트
    프로젝트 루트에서 실행한다.
    python -m tokenizer.char
    python -m unittest discover -s tests -p "test_char.py" -v
    검증 항목 기대 결과 실제 결과
    Known text round-trip 원본 복원 미확인
    결정론적 Vocabulary 같은 ID 미확인
    Unknown 처리 UNK 반환 미확인
    빈 문자열 정상 처리 미확인
    Special Tokens 정상 추가 및 제거 미확인
    JSON 저장 및 복원 ID 일치 미확인
    Unicode 및 공백 원본 복원 미확인
    잘못된 ID ValueError 미확인
    테스트는 임시 폴더를 사용해 저장·복원 기능을 검증하므로 기존 Vocabulary를 덮어쓰지 않는다. 아직 실제 테스트 실행 결과는 확인되지 않았다.
12. 핵심 복습
13. Tokenizer는 텍스트를 숫자로 바꾸는 도구다.
14. Vocabulary는 토큰과 ID의 대응 관계를 관리한다.
15. Encode는 문자에서 ID로 변환하고 Decode는 ID에서 문자로 복원한다.
16. Special Tokens는 시퀀스 구조와 미등록 문자 등을 표현한다.
17. Vocabulary를 저장하고 재사용해야 학습과 추론에서 동일한 ID를 유지할 수 있다.
    참고 자료

- Python Unicode HOWTO
- Python unicodedata
- Python JSON
- Python unittest
