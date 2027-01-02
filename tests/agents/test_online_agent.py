"""
Unit tests for OnlineAgent with multiple API providers.

Tests cover:
- OpenAI API
- Anthropic (Claude/Sonnet) API
- Groq API
- Grok (X.AI) API
"""

from unittest.mock import Mock, patch

import httpx
import pytest

from agents.agent_context import AgentContext
from agents.agent_settings import AgentSettings
from agents.online_agent import OnlineAgent
from app.environment import load_environment_dictionary


# Sample API responses for different providers
OPENAI_RESPONSE = {
    "id": "chatcmpl-test123",
    "object": "chat.completion",
    "created": 1728753308,
    "model": "gpt-4o",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "This is a test response from OpenAI.",
                "refusal": None,
            },
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 14,
        "completion_tokens": 8,
        "total_tokens": 22,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    },
    "system_fingerprint": None,
}

ANTHROPIC_RESPONSE = {
    "id": "msg_test456",
    "object": "chat.completion",
    "created": 1728753308,
    "model": "claude-3-5-sonnet-20241022",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "This is a test response from Anthropic Claude.",
                "refusal": None,
            },
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 14,
        "completion_tokens": 9,
        "total_tokens": 23,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    },
}

GROQ_RESPONSE = {
    "id": "chatcmpl-groq789",
    "object": "chat.completion",
    "created": 1728753308,
    "model": "llama-3.1-70b-versatile",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "This is a test response from Groq.",
                "refusal": None,
            },
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 14,
        "completion_tokens": 7,
        "total_tokens": 21,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    },
}

GROK_RESPONSE = {
    "id": "chatcmpl-grok101",
    "object": "chat.completion",
    "created": 1728753308,
    "model": "grok-2",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "This is a test response from Grok.",
                "refusal": None,
            },
            "logprobs": None,
            "finish_reason": "stop",
        }
    ],
    "usage": {
        "prompt_tokens": 14,
        "completion_tokens": 7,
        "total_tokens": 21,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    },
}


def create_mock_agent_context(include_world_processing: bool = False) -> AgentContext:
    """Create a mock agent context for testing."""
    settings = AgentSettings(
        name="test_agent",
        version="1.0",
        description="Test agent",
        max_tokens=100,
        n=1,
        temperature=0.7,
        top_p=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        include_world_processing=include_world_processing,
    )
    env = load_environment_dictionary()
    context = AgentContext(settings=settings, envs=env)
    return context


class TestOnlineAgentInitialization:
    """Test OnlineAgent initialization and configuration."""

    def test_openai_initialization(self):
        """Test initialization with OpenAI configuration."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-openai-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            assert agent.base_url == "https://api.openai.com/v1"
            assert agent.model == "gpt-4o"
            assert agent.api_key == "test-openai-key"
            assert "Authorization" in agent.headers
            assert agent.headers["Authorization"] == "Bearer test-openai-key"

    def test_anthropic_initialization(self):
        """Test initialization with Anthropic configuration."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-anthropic-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.anthropic.com/v1",
                model="claude-3-5-sonnet-20241022",
            )

            assert agent.base_url == "https://api.anthropic.com/v1"
            assert agent.model == "claude-3-5-sonnet-20241022"
            assert agent.api_key == "test-anthropic-key"

    def test_groq_initialization(self):
        """Test initialization with Groq configuration."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-groq-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.groq.com/openai/v1",
                model="llama-3.1-70b-versatile",
            )

            assert agent.base_url == "https://api.groq.com/openai/v1"
            assert agent.model == "llama-3.1-70b-versatile"
            assert agent.api_key == "test-groq-key"

    def test_grok_initialization(self):
        """Test initialization with Grok (X.AI) configuration."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROK_API_KEY": "test-grok-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.x.ai/v1", model="grok-2"
            )

            assert agent.base_url == "https://api.x.ai/v1"
            assert agent.model == "grok-2"
            assert agent.api_key == "test-grok-key"

    @pytest.mark.parametrize(
        "model_id",
        [
            "x-ai/grok-4.6",
            "x-ai/grok-4.7",
            "anthropic/claude-opus-5.5",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-haiku-5.5",
            "openai/gpt-6.1-terra",
            "openai/gpt-6.1-terra-20261026",
            "particle-ai/particle-1",
            "z-ai/glm-5.4",
            "z-ai/glm-5.4-20261202",
            "minimax/minimax-m4",
            "minimax/minimax-m4-20261203",
            "deepseek/deepseek-v4-pro-0813",
            "deepseek/deepseek-v4-pro-20260813",
            "mistralai/mistral-5-nano",
            "mistralai/mistral-5-nano-20261217",
            "fireworks/ember-1",
            "inception/mercury-3",
            "inclusionai/ling-3.1-flash",
            "qwen/qwen3.8-flash",
            "ibm-granite/granite-4.2-8b",
            "deepseek/deepseek-v4.1-flash-1017",
            "deepseek/deepseek-v4.1-flash",
            "tencent/hy4",
            "tencent/hy4-preview",
            "z-ai/glm-5.3-flash",
            "stealth/union-alpha",
            "meta/muse-wonder",
            "meta/muse-spark-open",
            "meta/muse-spark-1.3-contributor",
        ],
    )
    def test_openrouter_initialization(self, model_id):
        """Test OpenRouter key discovery and native tool support."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            assert agent.api_key == "test-openrouter-key"
            assert agent.headers["Authorization"] == "Bearer test-openrouter-key"
            assert agent.supports_native_tool_calling is True

    def test_meta_model_api_initialization(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"MODEL_API_KEY": "test-meta-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.meta.ai/v1",
                model="muse-spark-1.3",
            )

            assert agent.api_key == "test-meta-key"
            assert agent.headers["Authorization"] == "Bearer test-meta-key"
            assert agent.supports_native_tool_calling is True

    def test_explicit_api_key(self):
        """Test initialization with explicitly provided API key."""
        context = create_mock_agent_context()

        agent = OnlineAgent(
            agent_context=context,
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key="explicit-api-key",
        )

        assert agent.api_key == "explicit-api-key"

    def test_google_gemini_initialization(self):
        """Test Gemini key discovery and native tool support."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-gemini-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                model="gemini-3.8-flash",
            )

            assert agent.api_key == "test-gemini-key"
            assert agent.headers["Authorization"] == "Bearer test-gemini-key"
            assert agent.supports_native_tool_calling is True

    def test_native_gemini_endpoint_does_not_claim_openai_tool_support(self):
        context = create_mock_agent_context()

        agent = OnlineAgent(
            agent_context=context,
            base_url="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-3.8-flash",
            api_key="test-gemini-key",
        )

        assert agent.supports_native_tool_calling is False

    def test_backup_providers_configuration(self):
        """Test initialization with backup providers."""
        context = create_mock_agent_context()

        backup_providers = [
            {
                "base_url": "https://api.groq.com/openai/v1",
                "model": "llama-3.1-70b-versatile",
                "api_key": "backup-groq-key",
            }
        ]

        agent = OnlineAgent(
            agent_context=context,
            base_url="https://api.openai.com/v1",
            model="gpt-4o",
            api_key="primary-key",
            backup_providers=backup_providers,
        )

        assert len(agent.backup_providers) == 1
        assert agent.backup_providers[0]["model"] == "llama-3.1-70b-versatile"


class TestOnlineAgentAPIRequests:
    """Test API request handling for different providers."""

    @pytest.mark.parametrize(
        ("model_id", "reasoning_effort"),
        [
            ("x-ai/grok-4.6", "high"),
            ("x-ai/grok-4.7", "high"),
            ("meta/muse-spark-1.2-contributor", "medium"),
            ("meta/muse-wonder", "medium"),
            ("meta/muse-spark-1.3-contributor", "medium"),
        ],
    )
    def test_openrouter_models_apply_request_constraints(self, model_id, reasoning_effort):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 2,
                        "frequency_penalty": 0.5,
                        "presence_penalty": 0.5,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                if model_id in {
                    "x-ai/grok-4.7",
                    "meta/muse-wonder",
                    "meta/muse-spark-1.3-contributor",
                }:
                    assert "n" not in payload
                else:
                    assert payload["n"] == 2
                assert "frequency_penalty" not in payload
                assert "presence_penalty" not in payload
                assert "stop" not in payload
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["reasoning"] == {"effort": reasoning_effort}

    def test_muse_spark_13_contributor_omits_unsupported_n_and_keeps_tools(self):
        context = create_mock_agent_context()
        agent = OnlineAgent(
            agent_context=context,
            base_url="https://openrouter.ai/api/v1",
            model="meta/muse-spark-1.3-contributor",
            api_key="test-openrouter-key",
        )

        with patch.object(agent.client, "post") as mock_post:
            mock_response = Mock(status_code=200)
            mock_response.json.return_value = OPENAI_RESPONSE
            mock_post.return_value = mock_response

            agent._make_request(
                {
                    "model": "meta/muse-spark-1.3-contributor",
                    "messages": [{"role": "user", "content": "Test prompt"}],
                    "n": 2,
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                }
            )

            payload = mock_post.call_args.kwargs["json"]
            assert "n" not in payload
            assert payload["tools"][0]["function"]["name"] == "lookup"
            assert payload["reasoning"] == {"effort": "medium"}

    def test_meta_model_api_removes_unsupported_parameters(self, caplog):
        context = create_mock_agent_context()
        agent = OnlineAgent(
            agent_context=context,
            base_url="https://api.meta.ai/v1",
            model="muse-spark-1.3",
            api_key="test-meta-key",
        )

        with patch.object(agent.client, "post") as mock_post:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = OPENAI_RESPONSE
            mock_post.return_value = mock_response

            with caplog.at_level("DEBUG", logger="agents.online_agent"):
                agent._make_request(
                    {
                        "model": "muse-spark-1.3",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "frequency_penalty": 0.5,
                        "presence_penalty": 0.5,
                        "stop": "END",
                        "n": 2,
                    }
                )

            payload = mock_post.call_args.kwargs["json"]
            assert "frequency_penalty" not in payload
            assert "presence_penalty" not in payload
            assert "stop" not in payload
            assert "n" not in payload
            assert "Removed unsupported request parameters" in caplog.text
            assert "frequency_penalty, presence_penalty, stop, n" in caplog.text

    def test_glm53_flash_applies_reasoning_without_dropping_supported_parameters(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="z-ai/glm-5.3-flash",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "z-ai/glm-5.3-flash",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "frequency_penalty": 0.5,
                        "presence_penalty": 0.5,
                        "stop": "END",
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert payload["frequency_penalty"] == 0.5
                assert payload["presence_penalty"] == 0.5
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "max"}

    @pytest.mark.parametrize(
        "model_id",
        ["anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5"],
    )
    def test_claude_55_filters_sampling_defaults_and_keeps_native_tools(self, model_id: str):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "temperature" not in payload
                assert "top_p" not in payload
                assert "frequency_penalty" not in payload
                assert "presence_penalty" not in payload
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"
                assert payload["reasoning"] == {"effort": "high"}

    def test_claude_haiku_55_keeps_optional_reasoning_and_native_tools(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="anthropic/claude-haiku-5.5",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "anthropic/claude-haiku-5.5",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "reasoning": {"effort": "low"},
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert (
                    not {
                        "n",
                        "temperature",
                        "top_p",
                        "frequency_penalty",
                        "presence_penalty",
                    }
                    & payload.keys()
                )
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "low"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    def test_qwen38_flash_omits_unsupported_n_without_forcing_reasoning(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="qwen/qwen3.8-flash",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "qwen/qwen3.8-flash",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "reasoning" not in payload
                assert payload["tools"][0]["function"]["name"] == "lookup"

    def test_granite42_8b_omits_unsupported_n_and_keeps_native_tools(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="ibm-granite/granite-4.2-8b",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "ibm-granite/granite-4.2-8b",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 1.0
                assert payload["top_p"] == 0.95
                assert payload["frequency_penalty"] == 0.0
                assert payload["presence_penalty"] == 0.0
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert "reasoning" not in payload

    def test_ember1_omits_unsupported_n_and_preserves_native_tools(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="fireworks/ember-1",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "fireworks/ember-1",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "reasoning" not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    @pytest.mark.parametrize(
        "model_id",
        ["z-ai/glm-5.4", "z-ai/glm-5.4-20261202"],
    )
    def test_glm54_omits_n_and_preserves_sampling_reasoning_and_tools(
        self, model_id
    ):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.95,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "reasoning": {"effort": "high"},
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.95
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "high"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    @pytest.mark.parametrize(
        "model_id",
        ["minimax/minimax-m4", "minimax/minimax-m4-20261203"],
    )
    def test_minimax_m4_filters_unsupported_fields_and_preserves_tools(
        self, model_id
    ):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "reasoning": {"effort": "medium"},
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {"type": "json_object"},
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                for removed in ("n", "frequency_penalty", "presence_penalty", "stop"):
                    assert removed not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["reasoning"] == {"effort": "medium"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"] == {"type": "json_object"}

    @pytest.mark.parametrize(
        "model_id",
        ["deepseek/deepseek-v4-pro-0813", "deepseek/deepseek-v4-pro-20260813"],
    )
    def test_deepseek_v4_pro_0813_omits_n_and_preserves_sampling_and_tools(
        self, model_id
    ):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "reasoning": {"effort": "high"},
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "high"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    @pytest.mark.parametrize(
        "model_id",
        ["mistralai/mistral-5-nano", "mistralai/mistral-5-nano-20261217"],
    )
    def test_mistral_5_nano_omits_unsupported_params_and_applies_mandatory_reasoning(
        self, model_id
    ):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "temperature" not in payload
                assert payload["top_p"] == 0.9
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "high"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "reasoning": {"effort": "low"},
                    }
                )
                override_payload = mock_post.call_args.kwargs["json"]
                assert override_payload["reasoning"] == {"effort": "low"}

    def test_ling31_flash_omits_n_and_preserves_tools_and_optional_reasoning(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="inclusionai/ling-3.1-flash",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "inclusionai/ling-3.1-flash",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "reasoning" not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"

    @pytest.mark.parametrize(
        "model_id",
        ["particle-ai/particle-1", "particle-ai/particle-1-20261027"],
    )
    def test_particle1_omits_n_and_preserves_optional_reasoning_and_native_tools(self, model_id):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "reasoning": {"effort": "low"},
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "low"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    @pytest.mark.parametrize(
        "model_id,reasoning",
        [
            ("openai/gpt-6.1-terra", None),
            ("openai/gpt-6.1-terra-20261026", {"effort": "low"}),
        ],
    )
    def test_gpt61_terra_filters_unsupported_defaults_and_preserves_native_tools(
        self, model_id, reasoning
    ):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                request = {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Test prompt"}],
                    "n": 1,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "frequency_penalty": 0.2,
                    "presence_penalty": 0.1,
                    "stop": "END",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    "tool_choice": "auto",
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "result", "schema": {"type": "object"}},
                    },
                }
                if reasoning is not None:
                    request["reasoning"] = reasoning

                agent._make_request(request)

                payload = mock_post.call_args.kwargs["json"]
                assert (
                    not {
                        "n",
                        "temperature",
                        "top_p",
                        "frequency_penalty",
                        "presence_penalty",
                        "stop",
                    }
                    & payload.keys()
                )
                if reasoning is None:
                    assert "reasoning" not in payload
                else:
                    assert payload["reasoning"] == reasoning
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    def test_mercury3_filters_unsupported_defaults_and_preserves_native_tools(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="inception/mercury-3",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": "inception/mercury-3",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                        "reasoning": {"effort": "high"},
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "top_p" not in payload
                assert "frequency_penalty" not in payload
                assert "presence_penalty" not in payload
                assert payload["reasoning"] == {"effort": "high"}
                assert payload["temperature"] == 0.7
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    def test_muse_spark_open_applies_reasoning_and_preserves_native_tools(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="meta/muse-spark-open",
            )

            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = OPENAI_RESPONSE

            with patch.object(agent.client, "post", return_value=mock_response) as mock_post:
                agent._make_request(
                    {
                        "model": "meta/muse-spark-open",
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "frequency_penalty": 0.2,
                        "presence_penalty": 0.1,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 1.0
                assert payload["top_p"] == 1.0
                assert payload["frequency_penalty"] == 0.2
                assert payload["presence_penalty"] == 0.1
                assert payload["stop"] == "END"
                assert payload["reasoning"] == {"effort": "medium"}
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    @pytest.mark.parametrize(
        "model_id",
        ["deepseek/deepseek-v4.1-flash-1017", "deepseek/deepseek-v4.1-flash"],
    )
    def test_deepseek_v41_flash_preserves_tools_and_optional_reasoning(self, model_id):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 0.7,
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert payload["temperature"] == 0.7
                assert "reasoning" not in payload
                assert payload["tools"][0]["function"]["name"] == "lookup"

    def test_inferred_self_hosted_model_keeps_request_parameters_unchanged(self):
        payload = {
            "model": "myorg/qwen3.8-max-tuned",
            "messages": [{"role": "user", "content": "Test prompt"}],
            "n": 2,
            "temperature": 0.2,
            "top_p": 0.8,
            "frequency_penalty": 0.1,
            "presence_penalty": 0.1,
        }

        constrained = OnlineAgent._apply_model_request_requirements(payload)

        assert constrained == payload

    def test_routing_only_gemini_sibling_keeps_request_parameters_unchanged(self):
        payload = {
            "model": "gemini-3.8-flash-lite",
            "messages": [{"role": "user", "content": "Test prompt"}],
            "n": 1,
            "temperature": 0.2,
            "top_p": 0.8,
        }

        constrained = OnlineAgent._apply_model_request_requirements(payload)

        assert constrained == payload

    @pytest.mark.parametrize(
        "model_id",
        [
            "gemini-3.8-flash",
            "models/gemini-3.8-flash",
            "google/gemini-3.8-flash",
            "models/gemini-3.8-flash-latest",
            "google/gemini-3.8-flash-preview",
        ],
    )
    def test_gemini38_flash_omits_deprecated_sampling_parameters(self, model_id):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test-gemini-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "stop": "END",
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "temperature" not in payload
                assert "top_p" not in payload
                assert payload["frequency_penalty"] == 0.0
                assert payload["presence_penalty"] == 0.0
                assert payload["stop"] == "END"

    @pytest.mark.parametrize("model_id", ["tencent/hy4", "tencent/hy4-preview"])
    def test_hy4_models_omit_unsupported_defaults_and_keep_native_tools(self, model_id):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock(status_code=200)
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "n": 1,
                        "top_p": 1.0,
                        "frequency_penalty": 0.0,
                        "presence_penalty": 0.0,
                        "temperature": 0.9,
                        "stop": "END",
                        "tools": [{"type": "function", "function": {"name": "lookup"}}],
                        "tool_choice": "auto",
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {"name": "result", "schema": {"type": "object"}},
                        },
                    }
                )

                payload = mock_post.call_args.kwargs["json"]
                assert "n" not in payload
                assert "top_p" not in payload
                assert "frequency_penalty" not in payload
                assert "presence_penalty" not in payload
                assert "reasoning" not in payload
                assert payload["temperature"] == 0.9
                assert payload["stop"] == "END"
                assert payload["tools"][0]["function"]["name"] == "lookup"
                assert payload["tool_choice"] == "auto"
                assert payload["response_format"]["type"] == "json_schema"

    def test_union_alpha_completion_uses_openrouter_key_and_supported_parameters(self):
        context = create_mock_agent_context()
        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-openrouter-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model="stealth/union-alpha",
            )

        with patch.object(agent.client, "post") as mock_post:
            response = Mock(status_code=200)
            response.json.return_value = OPENAI_RESPONSE
            mock_post.return_value = response
            result = agent.complete_text(
                prompt="Hello",
                max_tokens=100,
                n=1,
                temperature=0.7,
                top_p=0.9,
                frequency_penalty=0.5,
                presence_penalty=0.5,
                stop="END",
            )

        assert result.choices[0].message.content == "This is a test response from OpenAI."
        assert mock_post.call_args.args[0] == "https://openrouter.ai/api/v1/chat/completions"
        assert (
            mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-openrouter-key"
        )
        payload = mock_post.call_args.kwargs["json"]
        assert payload["model"] == "stealth/union-alpha"
        assert payload["max_tokens"] == 100
        assert payload["temperature"] == 0.7
        assert payload["top_p"] == 0.9
        assert (
            not {"n", "frequency_penalty", "presence_penalty", "stop", "reasoning"} & payload.keys()
        )

    def test_openai_complete_text(self):
        """Test complete_text with OpenAI API."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-openai-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            # Mock the HTTP client
            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                result = agent.complete_text(prompt="Test prompt", max_tokens=100, temperature=0.7)

                # Verify the request was made
                assert mock_post.called
                call_args = mock_post.call_args
                assert "https://api.openai.com/v1/chat/completions" in call_args[0][0]

                # Verify the payload
                payload = call_args[1]["json"]
                assert payload["model"] == "gpt-4o"
                assert payload["messages"][-1]["content"] == "Test prompt"
                assert payload["max_tokens"] == 100
                assert payload["temperature"] == 0.7

                # Verify the response
                assert result.choices[0].message.content == "This is a test response from OpenAI."

    def test_anthropic_complete_text(self):
        """Test complete_text with Anthropic API."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-anthropic-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.anthropic.com/v1",
                model="claude-3-5-sonnet-20241022",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = ANTHROPIC_RESPONSE
                mock_post.return_value = mock_response

                result = agent.complete_text(
                    prompt="Test prompt for Claude", max_tokens=150, temperature=0.5
                )

                # Verify the request
                assert mock_post.called
                call_args = mock_post.call_args

                # Verify the payload
                payload = call_args[1]["json"]
                assert payload["model"] == "claude-3-5-sonnet-20241022"
                assert payload["messages"][-1]["content"] == "Test prompt for Claude"
                assert payload["max_tokens"] == 150
                assert payload["temperature"] == 0.5

                # Verify the response
                assert (
                    result.choices[0].message.content
                    == "This is a test response from Anthropic Claude."
                )

    def test_groq_complete_text(self):
        """Test complete_text with Groq API."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROQ_API_KEY": "test-groq-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.groq.com/openai/v1",
                model="llama-3.1-70b-versatile",
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = GROQ_RESPONSE
                mock_post.return_value = mock_response

                result = agent.complete_text(
                    prompt="Test prompt for Groq", max_tokens=200, temperature=0.8
                )

                # Verify the request
                assert mock_post.called
                call_args = mock_post.call_args
                assert "https://api.groq.com/openai/v1/chat/completions" in call_args[0][0]

                # Verify the payload
                payload = call_args[1]["json"]
                assert payload["model"] == "llama-3.1-70b-versatile"
                assert payload["messages"][-1]["content"] == "Test prompt for Groq"
                assert payload["max_tokens"] == 200

                # Verify the response
                assert result.choices[0].message.content == "This is a test response from Groq."

    def test_grok_complete_text(self):
        """Test complete_text with Grok (X.AI) API."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROK_API_KEY": "test-grok-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.x.ai/v1", model="grok-2"
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = GROK_RESPONSE
                mock_post.return_value = mock_response

                result = agent.complete_text(
                    prompt="Test prompt for Grok", max_tokens=120, temperature=0.9
                )

                # Verify the request
                assert mock_post.called
                call_args = mock_post.call_args
                assert "https://api.x.ai/v1/chat/completions" in call_args[0][0]

                # Verify the payload
                payload = call_args[1]["json"]
                assert payload["model"] == "grok-2"
                assert payload["messages"][-1]["content"] == "Test prompt for Grok"
                assert payload["max_tokens"] == 120

                # Verify the response
                assert result.choices[0].message.content == "This is a test response from Grok."

    def test_system_prompt_included(self):
        """Test that system prompt is correctly included in the request."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent.complete_text(
                    prompt="User message",
                    system_prompt="You are a helpful assistant.",
                    max_tokens=50,
                )

                # Verify system prompt is in the payload
                payload = mock_post.call_args[1]["json"]
                assert len(payload["messages"]) == 2
                assert payload["messages"][0]["role"] == "system"
                assert payload["messages"][0]["content"] == "You are a helpful assistant."
                assert payload["messages"][1]["role"] == "user"
                assert payload["messages"][1]["content"] == "User message"


class TestOnlineAgentRetryLogic:
    """Test retry and error handling logic."""

    def test_retry_on_failure(self):
        """Test that the agent retries on request failures."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
                max_retries=3,
            )

            with patch.object(agent.client, "post") as mock_post:
                # First two attempts fail, third succeeds
                mock_response_fail = Mock()
                mock_response_fail.status_code = 500
                mock_response_fail.text = "Internal Server Error"

                mock_response_success = Mock()
                mock_response_success.status_code = 200
                mock_response_success.json.return_value = OPENAI_RESPONSE

                mock_post.side_effect = [
                    mock_response_fail,
                    mock_response_fail,
                    mock_response_success,
                ]

                result = agent.complete_text(prompt="Test prompt", max_tokens=50)

                # Verify it was called 3 times
                assert mock_post.call_count == 3

                # Verify we got a successful result
                assert result.choices[0].message.content == "This is a test response from OpenAI."

    def test_max_retries_exceeded(self):
        """Test that an exception is raised when max retries is exceeded."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
                max_retries=2,
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 500
                mock_response.text = "Internal Server Error"
                mock_post.return_value = mock_response

                with pytest.raises(Exception, match="API request failed after"):
                    agent.complete_text(prompt="Test prompt", max_tokens=50)

                # Verify it was called max_retries times
                assert mock_post.call_count == 2

    def test_backup_provider_on_server_error(self):
        """Test that backup provider is used on server error."""
        context = create_mock_agent_context()

        backup_providers = [
            {
                "base_url": "https://api.groq.com/openai/v1",
                "model": "llama-3.1-70b-versatile",
                "api_key": "backup-key",
            }
        ]

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
                backup_providers=backup_providers,
                max_retries=1,
            )

            with patch.object(agent.client, "post") as mock_post:
                # Primary provider fails with 500
                mock_response_fail = Mock()
                mock_response_fail.status_code = 500
                mock_response_fail.text = "Internal Server Error"

                # Backup provider succeeds
                mock_response_success = Mock()
                mock_response_success.status_code = 200
                mock_response_success.json.return_value = GROQ_RESPONSE

                mock_post.side_effect = [mock_response_fail, mock_response_success]

                agent.complete_text(prompt="Test prompt", max_tokens=50)

                # Verify backup was called
                assert mock_post.call_count == 2

                # Verify the backup provider was used
                second_call_args = mock_post.call_args_list[1]
                assert "groq.com" in second_call_args[0][0]

    @pytest.mark.parametrize(
        ("model_id", "reasoning_effort"),
        [
            ("x-ai/grok-4.6", "high"),
            ("x-ai/grok-4.7", "high"),
            ("meta/muse-spark-1.2-contributor", "medium"),
            ("meta/muse-wonder", "medium"),
            ("meta/muse-spark-1.3-contributor", "medium"),
        ],
    )
    def test_openrouter_constraints_do_not_leak_to_backup_provider(
        self, model_id, reasoning_effort
    ):
        """Apply model-specific constraints independently for backup models."""
        context = create_mock_agent_context()
        backup_providers = [
            {
                "base_url": "https://api.groq.com/openai/v1",
                "model": "llama-3.1-70b-versatile",
                "api_key": "backup-key",
            }
        ]

        with patch.dict("os.environ", {"OPENROUTER_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://openrouter.ai/api/v1",
                model=model_id,
                backup_providers=backup_providers,
                max_retries=1,
            )

            with patch.object(agent.client, "post") as mock_post:
                primary_failure = Mock(status_code=500, text="Internal Server Error")
                backup_success = Mock(status_code=200)
                backup_success.json.return_value = GROQ_RESPONSE
                mock_post.side_effect = [primary_failure, backup_success]

                agent._make_request(
                    {
                        "model": model_id,
                        "messages": [{"role": "user", "content": "Test prompt"}],
                        "frequency_penalty": 0.5,
                        "presence_penalty": 0.5,
                        "stop": "END",
                    }
                )

                primary_payload = mock_post.call_args_list[0].kwargs["json"]
                backup_payload = mock_post.call_args_list[1].kwargs["json"]
                assert primary_payload["reasoning"] == {"effort": reasoning_effort}
                assert "frequency_penalty" not in primary_payload
                assert "presence_penalty" not in primary_payload
                assert "stop" not in primary_payload
                assert backup_payload["model"] == "llama-3.1-70b-versatile"
                assert backup_payload["frequency_penalty"] == 0.5
                assert backup_payload["presence_penalty"] == 0.5
                assert backup_payload["stop"] == "END"
                assert "reasoning" not in backup_payload

    def test_request_error_with_backup(self):
        """Test backup provider is used on request errors."""
        context = create_mock_agent_context()

        backup_providers = [
            {
                "base_url": "https://api.groq.com/openai/v1",
                "model": "llama-3.1-70b-versatile",
                "api_key": "backup-key",
            }
        ]

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.openai.com/v1",
                model="gpt-4o",
                backup_providers=backup_providers,
                max_retries=2,
            )

            with patch.object(agent.client, "post") as mock_post:
                # Primary provider has network error
                mock_response_success = Mock()
                mock_response_success.status_code = 200
                mock_response_success.json.return_value = GROQ_RESPONSE

                mock_post.side_effect = [
                    httpx.RequestError("Connection failed"),
                    httpx.RequestError("Connection failed"),
                    # Backup provider succeeds
                    mock_response_success,
                ]

                agent.complete_text(prompt="Test prompt", max_tokens=50)

                # Verify backup was eventually used
                assert mock_post.call_count == 3


class TestOnlineAgentEdgeCases:
    """Test edge cases and special scenarios."""

    def test_url_normalization(self):
        """Test that URLs are normalized correctly."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            # URL without trailing slash
            agent1 = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )
            assert agent1.base_url == "https://api.openai.com/v1"

            # URL with trailing slash
            agent2 = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1/", model="gpt-4o"
            )
            assert agent2.base_url == "https://api.openai.com/v1"

    def test_stop_sequence_parameter(self):
        """Test that stop sequences are included in the request."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent.complete_text(prompt="Test prompt", max_tokens=50, stop="END")

                # Verify stop sequence is in payload
                payload = mock_post.call_args[1]["json"]
                assert "stop" in payload
                assert payload["stop"] == "END"

    def test_all_generation_parameters(self):
        """Test that all generation parameters are correctly passed."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = OPENAI_RESPONSE
                mock_post.return_value = mock_response

                agent.complete_text(
                    prompt="Test prompt",
                    max_tokens=256,
                    n=2,
                    temperature=0.75,
                    top_p=0.95,
                    frequency_penalty=0.5,
                    presence_penalty=0.3,
                    stop="STOP",
                )

                # Verify all parameters are in payload
                payload = mock_post.call_args[1]["json"]
                assert payload["max_tokens"] == 256
                assert payload["n"] == 2
                assert payload["temperature"] == 0.75
                assert payload["top_p"] == 0.95
                assert payload["frequency_penalty"] == 0.5
                assert payload["presence_penalty"] == 0.3
                assert payload["stop"] == "STOP"


class TestOnlineAgentMultiProvider:
    """Test scenarios involving multiple providers."""

    @pytest.mark.parametrize(
        "provider,base_url,model,expected_content",
        [
            (
                "openai",
                "https://api.openai.com/v1",
                "gpt-4o",
                "This is a test response from OpenAI.",
            ),
            (
                "anthropic",
                "https://api.anthropic.com/v1",
                "claude-3-5-sonnet-20241022",
                "This is a test response from Anthropic Claude.",
            ),
            (
                "groq",
                "https://api.groq.com/openai/v1",
                "llama-3.1-70b-versatile",
                "This is a test response from Groq.",
            ),
            ("grok", "https://api.x.ai/v1", "grok-2", "This is a test response from Grok."),
        ],
    )
    def test_multiple_providers(self, provider, base_url, model, expected_content):
        """Test that all providers work correctly with parameterized tests."""
        context = create_mock_agent_context()

        # Map provider to response and env var
        response_map = {
            "openai": (OPENAI_RESPONSE, "OPENAI_API_KEY"),
            "anthropic": (ANTHROPIC_RESPONSE, "ANTHROPIC_API_KEY"),
            "groq": (GROQ_RESPONSE, "GROQ_API_KEY"),
            "grok": (GROK_RESPONSE, "GROK_API_KEY"),
        }

        response_data, env_var = response_map[provider]

        with patch.dict("os.environ", {env_var: f"test-{provider}-key"}):
            agent = OnlineAgent(agent_context=context, base_url=base_url, model=model)

            with patch.object(agent.client, "post") as mock_post:
                mock_response = Mock()
                mock_response.status_code = 200
                mock_response.json.return_value = response_data
                mock_post.return_value = mock_response

                result = agent.complete_text(prompt=f"Test prompt for {provider}", max_tokens=100)

                # Verify the request was made to the correct endpoint
                assert mock_post.called
                call_url = mock_post.call_args[0][0]
                assert base_url in call_url

                # Verify the response content
                assert result.choices[0].message.content == expected_content


class TestOnlineAgentAPIKeyRetrieval:
    """Test API key retrieval from environment."""

    def test_openai_api_key_from_env(self):
        """Test OpenAI API key is retrieved from environment."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"OPENAI_API_KEY": "env-openai-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.openai.com/v1", model="gpt-4o"
            )

            assert agent.api_key == "env-openai-key"

    def test_anthropic_api_key_from_env(self):
        """Test Anthropic API key is retrieved from environment."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "env-anthropic-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.anthropic.com/v1",
                model="claude-3-5-sonnet-20241022",
            )

            assert agent.api_key == "env-anthropic-key"

    def test_groq_api_key_from_env(self):
        """Test Groq API key is retrieved from environment."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROQ_API_KEY": "env-groq-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.groq.com/openai/v1",
                model="llama-3.1-70b-versatile",
            )

            assert agent.api_key == "env-groq-key"

    def test_grok_api_key_from_env(self):
        """Test Grok API key is retrieved from environment."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"GROK_API_KEY": "env-grok-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context, base_url="https://api.x.ai/v1", model="grok-2"
            )

            assert agent.api_key == "env-grok-key"

    def test_meta_model_api_key_from_env(self):
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"MODEL_API_KEY": "env-meta-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.meta.ai/v1",
                model="muse-spark-1.3",
            )

            assert agent.api_key == "env-meta-key"

    def test_custom_provider_requires_explicit_api_key(self):
        """Test custom endpoints do not use a generic API_KEY fallback."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"API_KEY": "generic-api-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.custom-provider.com/v1",
                model="custom-model",
            )

            assert agent.api_key is None

    def test_custom_provider_uses_explicit_api_key(self):
        """Test custom endpoints can still receive an explicit API key."""
        context = create_mock_agent_context()

        with patch.dict("os.environ", {"API_KEY": "generic-api-key"}, clear=True):
            agent = OnlineAgent(
                agent_context=context,
                base_url="https://api.custom-provider.com/v1",
                model="custom-model",
                api_key="explicit-key",
            )

            assert agent.api_key == "explicit-key"
