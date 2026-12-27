import json
from pathlib import Path


SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>"
]


class CharTokenizer:
    def __init__(self, vocab):
        if vocab[:4] != SPECIAL_TOKENS:
            raise ValueError("Invalid special tokens")

        if len(vocab) != len(set(vocab)):
            raise ValueError("Duplicate tokens")

        self.id_to_token = list(vocab)

        self.token_to_id = {
            token: i
            for i, token in enumerate(vocab)
        }

        self.pad_id = self.token_to_id["<pad>"]
        self.unk_id = self.token_to_id["<unk>"]
        self.bos_id = self.token_to_id["<bos>"]
        self.eos_id = self.token_to_id["<eos>"]

    @property
    def vocab_size(self):
        return len(self.id_to_token)

    @classmethod
    def from_text(cls, text):
        chars = sorted(set(text))

        vocab = SPECIAL_TOKENS + chars

        return cls(vocab)

    def encode(self, text, add_special_tokens=False):
        ids = []

        for char in text:
            token_id = self.token_to_id.get(
                char,
                self.unk_id
            )

            ids.append(token_id)

        if add_special_tokens:
            ids = [self.bos_id] + ids + [self.eos_id]

        return ids

    
    def decode(self, ids, skip_special_tokens=True):
        chars = []

        for token_id in ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError("Invalid token ID")

            if skip_special_tokens and token_id in (
                self.pad_id,
                self.bos_id,
                self.eos_id
            ):
                continue

            token = self.id_to_token[token_id]

            chars.append(token)

        return "".join(chars)

    def save(self, path):
        data = {
            "vocab": self.id_to_token
        }

        with Path(path).open(
            "x",
            encoding="utf-8"
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2
            )


    @classmethod
    def load(cls, path):
        with Path(path).open(
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        return cls(data["vocab"])


if __name__ == "__main__":
    tokenizer = CharTokenizer.from_text(
        "가나다 가"
    )

    print("Vocabulary:")
    print(tokenizer.token_to_id)

    ids = tokenizer.encode("가나다")

    print("Encode:", ids)
    print("Decode:", tokenizer.decode(ids))

    print(
        "Unknown:",
        tokenizer.encode("가라")
    )