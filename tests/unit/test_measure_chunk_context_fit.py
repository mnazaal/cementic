"""The token count of scripts/measure_chunk_context_fit.py, against a fake llama-server.

llama-server's `POST /tokenize` takes ``{"content": ...}`` and answers
``{"tokens": [...]}`` (llama.cpp tools/server/README.md). The script used to call
`/extras/tokenize/count`, which that server answers with HTTP 404.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "measure_chunk_context_fit.py"
_spec = importlib.util.spec_from_file_location("measure_chunk_context_fit_under_test", _PATH)
assert _spec is not None and _spec.loader is not None
fit = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fit
_spec.loader.exec_module(fit)


class FakeResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")

    def json(self) -> Any:
        return self.payload


class FakePost:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, url: str, json: dict[str, Any], timeout: float) -> FakeResponse:
        self.calls.append((url, json))
        return self.response


def test_counts_the_tokens_the_server_returns() -> None:
    post = FakePost(FakeResponse({"tokens": [1, 2, 3, 4, 5]}))
    assert fit.model_token_count("http://h:1", "some text", post=post) == 5


def test_posts_content_to_tokenize_not_the_extras_route() -> None:
    post = FakePost(FakeResponse({"tokens": [1]}))
    fit.model_token_count("http://h:1", "some text", post=post)
    url, body = post.calls[0]
    assert url == "http://h:1/tokenize"
    assert body["content"] == "some text"
    assert "input" not in body


def test_asks_for_the_special_tokens_the_embedding_path_adds() -> None:
    post = FakePost(FakeResponse({"tokens": [1]}))
    fit.model_token_count("http://h:1", "x", post=post)
    assert post.calls[0][1]["add_special"] is True


def test_an_http_error_is_raised_not_counted_as_zero() -> None:
    post = FakePost(FakeResponse({}, status=404))
    with pytest.raises(RuntimeError, match="404"):
        fit.model_token_count("http://h:1", "x", post=post)


def test_a_response_without_tokens_is_an_error() -> None:
    post = FakePost(FakeResponse({"count": 3}))
    with pytest.raises(ValueError, match="tokens"):
        fit.model_token_count("http://h:1", "x", post=post)


def test_the_script_no_longer_names_the_404_route() -> None:
    assert "/extras/tokenize/count" not in _PATH.read_text().split('"""', 2)[2]
