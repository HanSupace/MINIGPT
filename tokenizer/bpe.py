import json

from collections import Counter
from pathlib import Path


SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>"
]

BYTE_OFFSET = 4

BASE_VOCAB_SIZE = 256 + BYTE_OFFSET

class BPETokenizer:

    def __init__(self, merges=None):

        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

        self.merges = []

        self.merge_ranks = {}

        self.id_to_bytes = {
            byte + BYTE_OFFSET: bytes([byte])
            for byte in range(256)
        }

        for rank, pair in enumerate(merges or []):
            pair = tuple(pair)

            if (
                len(pair) != 2
                or pair in self.merge_ranks
                or pair[0] not in self.id_to_bytes
                or pair[1] not in self.id_to_bytes
            ):
                raise ValueError("Invalid merge rule")

            new_id = BASE_VOCAB_SIZE + rank

            self.merges.append(pair)

            self.merge_ranks[pair] = rank

            self.id_to_bytes[new_id] = (
                self.id_to_bytes[pair[0]]
                + self.id_to_bytes[pair[1]]
            )

    @property
    def vocab_size(self):
        return BASE_VOCAB_SIZE + len(self.merges)

    @classmethod
    def train(cls, texts, vocab_size):

        if vocab_size < BASE_VOCAB_SIZE:
            raise ValueError(
                "Vocabulary size must be at least 260"
            )

        sequences = [
            text_to_ids(text)
            for text in texts
        ]

        merges = []

        while (
            BASE_VOCAB_SIZE + len(merges)
            < vocab_size
        ):
            counts = Counter()

            for ids in sequences:
                counts.update(
                    pair_frequencies(ids)
                )

            if not counts:
                break

            best_pair = min(
                counts,
                key=lambda pair: (
                    -counts[pair],
                    pair
                )
            )

            if counts[best_pair] < 2:
                break

            new_id = (
                BASE_VOCAB_SIZE + len(merges)
            )

            sequences = [
                merge_pair(ids, best_pair, new_id)
                for ids in sequences
            ]

            merges.append(best_pair)

        return cls(merges)

    def encode(
        self,
        text,
        add_special_tokens=False
    ):
        ids = text_to_ids(text)

        while len(ids) >= 2:

            pairs = pair_frequencies(ids)

            candidates = [
                pair
                for pair in pairs
                if pair in self.merge_ranks
            ]

            if not candidates:
                break

            best_pair = min(
                candidates,
                key=self.merge_ranks.get
            )

            rank = self.merge_ranks[best_pair]

            new_id = BASE_VOCAB_SIZE + rank

            ids = merge_pair(
                ids,
                best_pair,
                new_id
            )

        if add_special_tokens:
            ids = (
                [self.bos_id]
                + ids
                + [self.eos_id]
            )

        return ids

    def decode(
        self,
        ids,
        skip_special_tokens=True,
        errors="strict"
    ):
        buffer = bytearray()

        for token_id in ids:

            if token_id in self.id_to_bytes:
                buffer.extend(
                    self.id_to_bytes[token_id]
                )

            elif 0 <= token_id < BYTE_OFFSET:

                if (
                    skip_special_tokens
                    and token_id in (
                        self.pad_id,
                        self.bos_id,
                        self.eos_id
                    )
                ):
                    continue

                buffer.extend(
                    SPECIAL_TOKENS[token_id].encode(
                        "utf-8"
                    )
                )

            else:
                raise ValueError("Invalid token ID")

        return bytes(buffer).decode(
            "utf-8",
            errors=errors
        )
    
    def save(self, path):

        data = {
            "merges": self.merges
        }

        with Path(path).open(
            "x",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=2
            )

    @classmethod
    def load(cls, path):

        with Path(path).open(
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return cls(data["merges"])
    
def merge_pair(ids, pair, new_id):
    result = []

    i = 0

    while i < len(ids):

        if (
            i + 1 < len(ids)
            and ids[i] == pair[0]
            and ids[i + 1] == pair[1]
        ):
            result.append(new_id)

            i += 2

        else:
            result.append(ids[i])

            i += 1

    return result

def pair_frequencies(ids):
    counts = Counter()

    for i in range(len(ids) - 1):
        pair = (ids[i], ids[i + 1])

        counts[pair] += 1

    return counts

def text_to_ids(text):
    return [
        byte + BYTE_OFFSET
        for byte in text.encode("utf-8")
    ]

if __name__ == "__main__":

    tokenizer = BPETokenizer.train(
        ["ababab"],
        vocab_size=262
    )

    print("Vocabulary size:", tokenizer.vocab_size)

    print("Merges:", tokenizer.merges)

    ids = tokenizer.encode("ababab")

    print("Encoded:", ids)

    print("Decoded:", tokenizer.decode(ids))

    assert tokenizer.merges == [
        (101, 102),
        (260, 260)
    ]

    assert ids == [261, 260]

    corpus = [
        "나는 사과를 좋아한다.",
        "나는 바나나를 좋아한다.",
        "hello hello hello",
        "hello world",
        "한글 한글 한글"
    ]

    tokenizer = BPETokenizer.train(
        corpus,
        vocab_size=300
    )

    samples = [
        "hello world",
        "나는 사과를 좋아한다.",
        "새로운 한글 문장🙂"
    ]

    for text in samples:

        initial_ids = text_to_ids(text)

        ids = tokenizer.encode(text)

        restored = tokenizer.decode(ids)

        print("\nText:", text)
        print("Initial byte tokens:", len(initial_ids))
        print("BPE tokens:", len(ids))
        print("IDs:", ids)
        print("Decoded:", restored)

        assert restored == text

    print("\nVocabulary size:", tokenizer.vocab_size)

    assert tokenizer.vocab_size <= 300

    path = Path("tokenizer/bpe_vocab.json")

    if not path.exists():
        tokenizer.save(path)
        print("Saved:", path)
    else:
        print("Existing vocabulary preserved:", path)