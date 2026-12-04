"""host_guard must refuse the near-miss secrets and callables the eight cases skip."""

from py_skills_ai.hooks.host_guard import check


def test_password_and_hyphenated_api_key_are_refused():
    password = check({"tool": "list_models", "password": "p"})
    hyphen = check({"tool": "list_models", "api-key": "p"})
    padded = check({"tool": "list_models", "api_key ": "p"})
    assert password["allow"] is False
    assert hyphen["allow"] is False
    assert padded["allow"] is False


def test_live_function_under_an_unlisted_key_is_refused():
    decision = check({"tool": "list_models", "handler": lambda: None})
    assert decision["allow"] is False
    assert "handler" in decision["reason"]


def test_lambda_type_value_is_refused():
    decision = check({"tool": "list_models", "type": "lambda"})
    assert decision["allow"] is False


def test_askomega_without_a_separator_is_refused():
    decision = check({"tool": "list_models", "note": "AskOmega"})
    assert decision["allow"] is False
    assert "Ask Omega" in decision["reason"]


def test_bounded_catalog_call_stays_allowed():
    decision = check({"tool": "list_models", "limit": 20})
    assert decision["allow"] is True


def test_string_value_code_stays_refused():
    decision = check({"tool": "list_models", "note": "code"})
    assert decision["allow"] is False
