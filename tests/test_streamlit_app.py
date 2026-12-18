"""Offline smoke test for the local Streamlit application surface."""

import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT))


class StreamlitSmokeTests(unittest.TestCase):
    def test_app_renders_all_views_and_portfolio_controls(self):
        app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, "Streamlit app raised an exception")
        self.assertTrue(any(button.key == "run_portfolio_reserve" for button in app.button))
        self.assertTrue(any(widget.key == "portfolio_paths" for widget in app.select_slider))
        self.assertEqual(len(app.tabs), 3)


if __name__ == "__main__":
    unittest.main()
