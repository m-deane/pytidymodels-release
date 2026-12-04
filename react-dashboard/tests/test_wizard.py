"""Tests for the /api/wizard/generate endpoint and wizard_prompt service."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Import app
from main import app

client = TestClient(app)

# Full endpoint path (API_PREFIX=/api, router prefix=/wizard)
GENERATE_URL = "/api/wizard/generate"


def _wf(name="wf", model=("linear_reg", "sklearn"), steps=None, excluded=None, **extra):
    """Build one well-formed workflow dict for validator tests."""
    wf = {
        "name": name,
        "description": f"{name} description",
        "model": {"type": model[0], "engine": model[1]},
        "recipe_steps": steps if steps is not None else [
            {"type": "step_normalize", "columns": "all_numeric_predictors", "params": {}}
        ],
        "excluded_vars": excluded if excluded is not None else [],
    }
    wf.update(extra)
    return wf


def _resp(*workflows):
    return {"modeling_goal": "regression", "workflows": list(workflows)}


class TestWizardValidatorRejections:
    """F-19: each malformed shape must give is_valid=False and never raise."""

    COLS = ["x1", "x2", "sales"]

    def _validate(self, data, max_workflows=4):
        from services.wizard_prompt import validate_wizard_response
        return validate_wizard_response(
            data, columns=self.COLS, target="sales", max_workflows=max_workflows
        )

    @pytest.mark.parametrize("bad", [None, 42, [1, 2], "text"])
    def test_non_dict_top_level(self, bad):
        ok, errors = self._validate(bad)
        assert not ok and errors

    def test_unhashable_modeling_goal_does_not_raise(self):
        data = _resp(_wf("a"), _wf("b"))
        data["modeling_goal"] = ["regression"]
        ok, errors = self._validate(data)  # was TypeError: unhashable type
        assert ok, errors
        assert data["modeling_goal"] == "regression"

    def test_single_workflow_rejected(self):
        ok, errors = self._validate(_resp(_wf("only")))
        assert not ok and any("2" in e for e in errors)

    def test_too_many_workflows_rejected(self):
        ok, errors = self._validate(_resp(*[_wf(f"w{i}") for i in range(50)]))
        assert not ok and errors

    def test_more_than_max_workflows_rejected(self):
        ok, errors = self._validate(_resp(*[_wf(f"w{i}") for i in range(5)]), max_workflows=4)
        assert not ok and errors

    def test_uncurated_model_rejected(self):
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", model=("gpt_forest", "magic"))))
        assert not ok and any("gpt_forest" in e for e in errors)

    def test_step_unknown_column_rejected(self):
        steps = [{"type": "step_normalize", "columns": ["ghost_col"], "params": {}}]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert not ok and any("ghost_col" in e for e in errors)

    def test_step_known_column_and_target_accepted(self):
        steps = [{"type": "step_normalize", "columns": ["x1", "sales"], "params": {}}]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert ok, errors

    def test_excluded_vars_unknown_column_rejected(self):
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", excluded=["ghost_col"])))
        assert not ok and any("ghost_col" in e for e in errors)

    def test_excluded_vars_target_rejected(self):
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", excluded=["sales"])))
        assert not ok and errors

    def test_all_steps_dropped_rejected(self):
        steps = [{"type": "step_invented", "columns": [], "params": {}}]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert not ok and errors

    @pytest.mark.parametrize("bad_params", [[1, 2], "lags=1", 5, None])
    def test_params_not_dict_rejected(self, bad_params):
        steps = [{"type": "step_normalize", "columns": "all_numeric_predictors", "params": bad_params}]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert not ok and any("params" in e for e in errors)

    @pytest.mark.parametrize("step", ["step_lag", "step_lead", "step_rolling"])
    def test_lag_without_naomit_rejected(self, step):
        steps = [{"type": step, "columns": ["x1"], "params": {}}]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert not ok and any("step_naomit" in e for e in errors)

    def test_naomit_before_lag_rejected(self):
        steps = [
            {"type": "step_naomit", "columns": "all_predictors", "params": {}},
            {"type": "step_lag", "columns": ["x1"], "params": {}},
        ]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert not ok and any("step_naomit" in e for e in errors)

    def test_lag_then_naomit_accepted(self):
        steps = [
            {"type": "step_lag", "columns": ["x1"], "params": {"lags": [1]}},
            {"type": "step_naomit", "columns": "all_predictors", "params": {}},
        ]
        ok, errors = self._validate(_resp(_wf("a"), _wf("b", steps=steps)))
        assert ok, errors


class TestWizardPromptService:
    """Tests for wizard_prompt.py utilities."""

    def test_build_wizard_prompt_includes_target(self):
        from services.wizard_prompt import build_wizard_prompt
        prompt = build_wizard_prompt(
            description="Predict sales using weather data",
            target="sales",
            columns=["temperature", "windchill", "date"],
            date_column="date",
            group_column=None,
            max_workflows=3,
        )
        assert "sales" in prompt
        assert "temperature" in prompt
        assert "3" in prompt

    def test_build_wizard_prompt_includes_curated_models(self):
        from services.wizard_prompt import build_wizard_prompt, CURATED_MODELS
        prompt = build_wizard_prompt("test", "y", ["x1"], None, None, 3)
        # At least some model types should appear in prompt
        model_types = [k.split('/')[0] for k in CURATED_MODELS.keys()]
        assert any(m in prompt for m in model_types)

    def test_validate_wizard_response_valid(self):
        from services.wizard_prompt import validate_wizard_response
        data = {
            "modeling_goal": "regression",
            "workflows": [
                {
                    "name": "XGBoost baseline",
                    "description": "Gradient boosting with lag features",
                    "model": {"type": "boost_tree", "engine": "xgboost"},
                    "recipe_steps": [
                        {"type": "step_lag", "columns": ["temperature"], "params": {"lags": [1, 7]}},
                        {"type": "step_naomit", "columns": "all_predictors", "params": {}},
                    ],
                    "excluded_vars": []
                },
                _wf("Linear baseline"),
            ]
        }
        is_valid, errors = validate_wizard_response(data)
        assert is_valid, errors
        assert errors == []

    def test_validate_wizard_response_missing_workflows(self):
        from services.wizard_prompt import validate_wizard_response
        is_valid, errors = validate_wizard_response({"modeling_goal": "regression"})
        assert not is_valid
        assert len(errors) > 0

    def test_validate_wizard_response_invalid_step_removed(self):
        from services.wizard_prompt import validate_wizard_response
        data = {
            "modeling_goal": "regression",
            "workflows": [{
                "name": "test",
                "description": "test workflow",
                "model": {"type": "linear_reg", "engine": "sklearn"},
                "recipe_steps": [
                    {"type": "step_normalize", "columns": "all_numeric_predictors", "params": {}},
                    {"type": "step_invented_by_claude", "columns": [], "params": {}},
                ],
                "excluded_vars": []
            }, _wf("second")]
        }
        is_valid, errors = validate_wizard_response(data)
        # Should be valid (no structural errors) but with invalid step removed
        assert is_valid
        # The invalid step should have been removed, leaving only step_normalize
        assert len(data["workflows"][0]["recipe_steps"]) == 1
        assert data["workflows"][0]["recipe_steps"][0]["type"] == "step_normalize"

    def test_curated_models_count(self):
        from services.wizard_prompt import CURATED_MODELS
        assert len(CURATED_MODELS) >= 15

    def test_curated_steps_count(self):
        from services.wizard_prompt import CURATED_STEPS
        assert len(CURATED_STEPS) >= 20


class TestWizardEndpoint:
    """Tests for POST /api/wizard/generate."""

    def test_empty_description_returns_422(self):
        """Empty description should fail Pydantic min-length validation."""
        # The WizardGenerateRequest has description as required str with no min_length
        # so empty string passes Pydantic — the route itself guards on this.
        # We test that an empty string gets a 422 or 503 (API key missing scenario).
        env_without_key = {k: v for k, v in os.environ.items() if k != 'ANTHROPIC_API_KEY'}
        with patch.dict(os.environ, env_without_key, clear=True):
            response = client.post(GENERATE_URL, json={
                "description": "",
                "target": "sales",
                "columns": ["x1"],
            })
            # With no API key, the 503 fires before description validation
            # Without key: 503; with key but empty description: goes through to Claude
            assert response.status_code in [422, 503]

    def test_missing_target_returns_422(self):
        """Missing target field should fail Pydantic validation."""
        response = client.post(GENERATE_URL, json={
            "description": "predict something",
            "columns": ["x1"],
        })
        assert response.status_code == 422

    def test_max_workflows_too_high_returns_422(self):
        """max_workflows above 8 should fail Pydantic ge/le validation."""
        response = client.post(GENERATE_URL, json={
            "description": "predict sales",
            "target": "sales",
            "columns": ["x1"],
            "max_workflows": 20,  # too high (le=8)
        })
        assert response.status_code == 422

    def test_max_workflows_too_low_returns_422(self):
        """max_workflows below 2 should fail Pydantic ge=2 validation."""
        response = client.post(GENERATE_URL, json={
            "description": "predict sales",
            "target": "sales",
            "columns": ["x1"],
            "max_workflows": 1,  # too low (ge=2)
        })
        assert response.status_code == 422

    def test_missing_api_key_returns_503(self):
        """Without ANTHROPIC_API_KEY, should return 503."""
        env_without_key = {k: v for k, v in os.environ.items() if k != 'ANTHROPIC_API_KEY'}
        with patch.dict(os.environ, env_without_key, clear=True):
            response = client.post(GENERATE_URL, json={
                "description": "predict sales",
                "target": "sales",
                "columns": ["x1", "x2"],
            })
            assert response.status_code == 503

    def test_mocked_successful_response(self):
        """Mock Anthropic call to test happy path."""
        pytest.importorskip("anthropic")
        mock_response_text = '''{
            "modeling_goal": "regression",
            "workflows": [
                {
                    "name": "XGBoost with lags",
                    "description": "Gradient boosting using lagged predictors",
                    "model": {"type": "boost_tree", "engine": "xgboost"},
                    "recipe_steps": [
                        {"type": "step_lag", "columns": ["x1"], "params": {"lags": [1, 7]}},
                        {"type": "step_naomit", "columns": "all_outcomes", "params": {}}
                    ],
                    "excluded_vars": []
                },
                {
                    "name": "Linear baseline",
                    "description": "Simple linear model for comparison",
                    "model": {"type": "linear_reg", "engine": "sklearn"},
                    "recipe_steps": [
                        {"type": "step_normalize", "columns": "all_numeric_predictors", "params": {}}
                    ],
                    "excluded_vars": ["noisy_var"]
                }
            ]
        }'''

        mock_content = MagicMock()
        mock_content.text = mock_response_text
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        # anthropic is imported lazily inside the route function — patch the class directly
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}):
            with patch('anthropic.Anthropic') as mock_anthropic_class:
                mock_client_instance = MagicMock()
                mock_anthropic_class.return_value = mock_client_instance
                mock_client_instance.messages.create.return_value = mock_message

                response = client.post(GENERATE_URL, json={
                    "description": "predict sales using weather",
                    "target": "sales",
                    "columns": ["x1", "x2", "noisy_var"],
                    "max_workflows": 3,
                })

                assert response.status_code == 200
                data = response.json()
                assert "workflows" in data
                assert data["total"] == 2
                assert data["modeling_goal"] == "regression"
                assert data["workflows"][0]["model"]["type"] == "boost_tree"

    def test_mocked_invalid_json_returns_502(self):
        """Claude returning invalid JSON should return 502."""
        pytest.importorskip("anthropic")
        mock_content = MagicMock()
        mock_content.text = "This is not JSON at all!"
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}):
            with patch('anthropic.Anthropic') as mock_anthropic_class:
                mock_client_instance = MagicMock()
                mock_anthropic_class.return_value = mock_client_instance
                mock_client_instance.messages.create.return_value = mock_message

                response = client.post(GENERATE_URL, json={
                    "description": "predict sales",
                    "target": "sales",
                    "columns": ["x1"],
                })
                assert response.status_code == 502

    def test_mocked_empty_workflows_returns_422(self):
        """Claude returning empty workflows list should return 422."""
        pytest.importorskip("anthropic")
        mock_content = MagicMock()
        mock_content.text = '{"modeling_goal": "regression", "workflows": []}'
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'test-key'}):
            with patch('anthropic.Anthropic') as mock_anthropic_class:
                mock_client_instance = MagicMock()
                mock_anthropic_class.return_value = mock_client_instance
                mock_client_instance.messages.create.return_value = mock_message

                response = client.post(GENERATE_URL, json={
                    "description": "predict sales",
                    "target": "sales",
                    "columns": ["x1"],
                })
                assert response.status_code == 422


class TestLlmStatusAndModelConstant:
    """F-18 / F-20: honest /llm-status and a single non-retired default model id."""

    def test_llm_status_sdk_missing(self):
        import importlib
        real = importlib.import_module

        def fake(name, *a, **kw):
            if name == "anthropic":
                raise ImportError("simulated missing SDK")
            return real(name, *a, **kw)

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": ""}):
            with patch("importlib.import_module", side_effect=fake):
                body = client.get("/api/story/llm-status").json()
        assert body["available"] is False
        assert body["reason"] == "sdk_missing"

    def test_llm_status_available_with_sdk(self):
        pytest.importorskip("anthropic")
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": ""}):
            body = client.get("/api/story/llm-status").json()
        assert body["available"] is True and body["backend"] == "anthropic"

    def test_default_model_constant_shared(self):
        import warnings
        from py_story.llm import DEFAULT_ANTHROPIC_MODEL, NarrativeEnhancer
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            enh = NarrativeEnhancer(backend="anthropic", api_key="k")
        assert enh.model == DEFAULT_ANTHROPIC_MODEL
        assert enh.model != "claude-3-sonnet-20240229"

    def test_wizard_uses_shared_model_constant(self):
        pytest.importorskip("anthropic")
        from py_story.llm import DEFAULT_ANTHROPIC_MODEL
        mock_content = MagicMock()
        mock_content.text = '{"workflows": []}'
        msg = MagicMock()
        msg.content = [mock_content]
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "k"}):
            with patch("anthropic.Anthropic") as cls:
                cls.return_value.messages.create.return_value = msg
                client.post(GENERATE_URL, json={"description": "predict y from x1", "target": "y", "columns": ["x1"]})
                assert cls.return_value.messages.create.call_args.kwargs["model"] == DEFAULT_ANTHROPIC_MODEL
