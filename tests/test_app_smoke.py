"""Optional full-app smoke test (slower: imports Streamlit + LlamaIndex stack)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_app_initial_screen_renders_without_exceptions():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run(timeout=120)

    assert not at.exception
    assert any("Chat with your PDF" in title.value for title in at.title)
    assert len(at.chat_input) == 1
    assert len(at.file_uploader) == 1
    assert len(at.selectbox) >= 2  # Ollama model + retrieval mode
    assert len(at.slider) >= 2
