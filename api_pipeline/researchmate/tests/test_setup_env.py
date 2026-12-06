from pathlib import Path
import tempfile
import unittest

import setup_env


class TestSetupEnv(unittest.TestCase):
    def test_mask_secret_hides_middle(self):
        self.assertEqual(setup_env.mask_secret("gsk_1234567890abcd"), "gsk_...abcd")
        self.assertEqual(setup_env.mask_secret("short"), "*****")

    def test_write_and_read_env_file_preserves_existing_values(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            env_path = Path(tmp_dir) / ".env"
            setup_env.write_env_file("gsk_first_secret_key", env_path=env_path)
            parsed = setup_env.read_existing_env(env_path)
            self.assertEqual(parsed["GROQ_API_KEY"], "gsk_first_secret_key")
            self.assertEqual(parsed["GROQ_MODEL"], setup_env.DEFAULT_MODEL)

            # Updating without overriding api_key preserves existing key.
            setup_env.write_env_file(None, model="llama-3.3-70b-versatile", env_path=env_path)
            updated = setup_env.read_existing_env(env_path)
            self.assertEqual(updated["GROQ_API_KEY"], "gsk_first_secret_key")
            self.assertEqual(updated["GROQ_MODEL"], "llama-3.3-70b-versatile")


if __name__ == "__main__":
    unittest.main()
