from pathlib import Path
import unittest
from unittest.mock import patch

try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # pragma: no cover
    AppTest = None

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class AppSmokeTests(unittest.TestCase):
    def test_offline_app_answers_with_citation(self):
        with patch.dict("os.environ", {"RAG_APP_BACKEND": "offline"}):
            app = AppTest.from_file(APP, default_timeout=60).run()
            app.text_input[0].set_value("Which identifier do I register for Cedar-Devices?")
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(any("OPS-10" in m.value for m in app.markdown))


if __name__ == "__main__":
    unittest.main()
