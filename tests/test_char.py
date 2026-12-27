import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tokenizer.char import CharTokenizer


class TestCharTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = CharTokenizer.from_text(
            "가나다 가"
        )

    def test_round_trip(self):
        text = "가 나다"

        ids = self.tokenizer.encode(text)

        result = self.tokenizer.decode(ids)

        self.assertEqual(result, text)

    def test_deterministic_vocab(self):
        other = CharTokenizer.from_text("다 나가가")

        self.assertEqual(
            self.tokenizer.token_to_id,
            other.token_to_id
        )

    def test_unknown(self):
        ids = self.tokenizer.encode("가라")

        self.assertEqual(ids, [5, 1])

        self.assertEqual(
            self.tokenizer.decode(ids),
            "가<unk>"
        )

    def test_empty_text(self):
        self.assertEqual(
            self.tokenizer.encode(""),
            []
        )

        self.assertEqual(
            self.tokenizer.decode([]),
            ""
        )

    def test_special_tokens(self):
        ids = self.tokenizer.encode(
            "가나",
            add_special_tokens=True
        )

        self.assertEqual(ids, [2, 5, 6, 3])

        self.assertEqual(
            self.tokenizer.decode(ids),
            "가나"
        )

        self.assertEqual(
            self.tokenizer.decode(
                ids,
                skip_special_tokens=False
            ),
            "<bos>가나<eos>"
        )

    def test_save_load(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vocab.json"

            self.tokenizer.save(path)

            restored = CharTokenizer.load(path)

            self.assertEqual(
                self.tokenizer.token_to_id,
                restored.token_to_id
            )

            self.assertEqual(
                self.tokenizer.encode("가나다"),
                restored.encode("가나다")
            )

    def test_unicode_and_whitespace(self):
        text = "한글\n"

        tokenizer = CharTokenizer.from_text(text)

        self.assertEqual(
            tokenizer.decode(tokenizer.encode(text)),
            text
        )

    def test_invalid_id(self):
        with self.assertRaises(ValueError):
            self.tokenizer.decode([-1])

        with self.assertRaises(ValueError):
            self.tokenizer.decode([999])