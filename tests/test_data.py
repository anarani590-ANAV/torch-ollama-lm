import json
import tempfile
import unittest
from pathlib import Path

from src.data import format_chat_example, load_examples


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is False
        return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


class DataTests(unittest.TestCase):
    def write_data(self, content: str) -> Path:
        temporary_file = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", delete=False
        )
        self.addCleanup(Path(temporary_file.name).unlink, missing_ok=True)
        with temporary_file:
            temporary_file.write(content)
        return Path(temporary_file.name)

    def test_loads_valid_jsonl_and_skips_blank_lines(self):
        path = self.write_data(
            '\n{"prompt":"hello","response":"hi"}\n\n'
        )
        self.assertEqual(
            load_examples(path), [{"prompt": "hello", "response": "hi"}]
        )

    def test_rejects_missing_or_empty_fields(self):
        path = self.write_data(json.dumps({"prompt": "hello", "response": " "}))
        with self.assertRaisesRegex(ValueError, "response"):
            load_examples(path)

    def test_rejects_invalid_json_and_non_object_rows(self):
        for content in ("{invalid}\n", '["not", "an", "object"]\n'):
            with self.subTest(content=content):
                path = self.write_data(content)
                with self.assertRaises(ValueError):
                    load_examples(path)

    def test_rejects_empty_dataset(self):
        path = self.write_data(" \n")
        with self.assertRaisesRegex(ValueError, "no training examples"):
            load_examples(path)

    def test_formats_as_user_and_assistant_messages(self):
        text = format_chat_example(
            FakeTokenizer(), {"prompt": "hello", "response": "hi"}
        )
        self.assertEqual(text, "user: hello\nassistant: hi")


if __name__ == "__main__":
    unittest.main()
