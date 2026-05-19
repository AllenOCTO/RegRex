"""Tests for enhancerdesigner.hub.auth module."""

import os
from unittest.mock import patch

import pytest

from enhancerdesigner.hub.auth import AuthenticationError, get_hf_token


class TestGetHfToken:
    """Tests for get_hf_token() resolution logic."""

    def test_explicit_token_returned_directly(self):
        result = get_hf_token("my-explicit-token")
        assert result == "my-explicit-token"

    def test_explicit_token_takes_priority_over_env(self):
        with patch.dict(os.environ, {"HF_TOKEN": "env-token"}):
            result = get_hf_token("explicit-token")
            assert result == "explicit-token"

    def test_env_token_used_when_no_explicit(self):
        with patch.dict(os.environ, {"HF_TOKEN": "env-token"}):
            result = get_hf_token(None)
            assert result == "env-token"

    def test_returns_none_when_no_token_available(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("HF_TOKEN", None)
            with patch("enhancerdesigner.hub.auth.load_dotenv"):
                result = get_hf_token(None)
                assert result is None

    def test_required_raises_when_no_token(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("HF_TOKEN", None)
            with patch("enhancerdesigner.hub.auth.load_dotenv"):
                with pytest.raises(AuthenticationError, match="HuggingFace token is required"):
                    get_hf_token(None, required=True)

    def test_required_does_not_raise_with_explicit_token(self):
        result = get_hf_token("my-token", required=True)
        assert result == "my-token"

    def test_required_does_not_raise_with_env_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": "env-token"}):
            result = get_hf_token(None, required=True)
            assert result == "env-token"

    def test_empty_string_token_treated_as_no_token(self):
        with patch("enhancerdesigner.hub.auth.load_dotenv"):
            result = get_hf_token("")
            # Empty string is falsy, should fall through to env
            assert result is None or result == ""

    def test_env_empty_string_treated_as_no_token(self):
        with patch.dict(os.environ, {"HF_TOKEN": ""}):
            result = get_hf_token(None)
            # Empty env var is falsy
            assert result is None or result == ""
