import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizer.bpe import (
    BPETokenizer,
    merge_pair
)


class TestBPETokenizer(unittest.TestCase):

    def setUp(self):

        self.tokenizer = BPETokenizer.train(
            [
                "hello hello",
                "안녕하세요 안녕하세요"
            ],
            vocab_size=300
        )

    def test_round_trip(self):

        samples = [
            "hello world",
            "안녕하세요",
            "새로운 한글🙂",
            "공백과\n줄바꿈"
        ]

        for text in samples:

            ids = self.tokenizer.encode(text)

            self.assertEqual(
                self.tokenizer.decode(ids),
                text
            )

    def test_toy_corpus(self):

        tokenizer = BPETokenizer.train(
            ["ababab"],
            vocab_size=262
        )

        self.assertEqual(
            tokenizer.merges,
            [(101, 102), (260, 260)]
        )

        self.assertEqual(
            tokenizer.encode("ababab"),
            [261, 260]
        )

    def test_tie_break(self):

        tokenizer = BPETokenizer.train(
            ["ba", "ab", "ba", "ab"],
            vocab_size=261
        )

        self.assertEqual(
            tokenizer.merges,
            [(101, 102)]
        )

    def test_merge_rank(self):

        tokenizer = BPETokenizer([
            (102, 103),
            (101, 102)
        ])

        self.assertEqual(
            tokenizer.encode("abc"),
            [101, 260]
        )

    def test_non_overlapping_merge(self):

        self.assertEqual(
            merge_pair(
                [101, 101, 101],
                (101, 101),
                260
            ),
            [260, 101]
        )

    def test_deterministic(self):

        corpus = ["hello hello", "안녕 안녕"]

        first = BPETokenizer.train(corpus, 280)

        second = BPETokenizer.train(corpus, 280)

        self.assertEqual(
            first.merges,
            second.merges
        )

        self.assertEqual(
            first.encode("hello 안녕"),
            second.encode("hello 안녕")
        )

    def test_save_load(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "bpe.json"

            self.tokenizer.save(path)

            restored = BPETokenizer.load(path)

            self.assertEqual(
                self.tokenizer.merges,
                restored.merges
            )

            self.assertEqual(
                self.tokenizer.encode("hello 한글"),
                restored.encode("hello 한글")
            )

    def test_empty_and_special_tokens(self):

        self.assertEqual(
            self.tokenizer.encode(""),
            []
        )

        self.assertEqual(
            self.tokenizer.decode([]),
            ""
        )

        self.assertEqual(
            self.tokenizer.encode(
                "",
                add_special_tokens=True
            ),
            [2, 3]
        )

        self.assertEqual(
            self.tokenizer.decode([0, 2, 3]),
            ""
        )

    def test_vocab_limit(self):

        tokenizer = BPETokenizer.train(
            ["ababab"],
            vocab_size=261
        )

        self.assertEqual(
            tokenizer.vocab_size,
            261
        )

        base = BPETokenizer.train(
            [""],
            vocab_size=300
        )

        self.assertEqual(
            base.vocab_size,
            260
        )

    def test_invalid_input(self):

        with self.assertRaises(ValueError):
            BPETokenizer.train(["test"], 259)

        with self.assertRaises(ValueError):
            self.tokenizer.decode([9999])