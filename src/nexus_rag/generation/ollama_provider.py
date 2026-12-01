"""Lazy ChatOllama structured invocation with external tracing disabled."""

from typing import Any

from langchain_core.prompt_values import ChatPromptValue

from nexus_rag.config import Settings
from nexus_rag.generation.base import ProviderError
from nexus_rag.generation.models import LLMResponse, ModelAnswer, TokenUsage


class OllamaProvider:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._structured: Any = None

    def _build_chain(self) -> Any:
        from langchain_ollama import ChatOllama

        chat = ChatOllama(
            model=self.settings.llm_model,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.llm_temperature,
            num_ctx=self.settings.llm_context_window,
            num_predict=self.settings.llm_max_output_tokens,
            client_kwargs={
                "timeout": self.settings.llm_request_timeout,
                "trust_env": False,
            },
            validate_model_on_init=False,
        )
        return chat.with_structured_output(
            ModelAnswer, method="json_schema", include_raw=True
        )

    def generate(self, prompt: ChatPromptValue) -> LLMResponse:
        import httpx
        from langsmith import tracing_context
        from ollama import ResponseError

        try:
            # This context overrides ambient LangSmith tracing flags for this call.
            with tracing_context(enabled=False):
                if self._structured is None:
                    self._structured = self._build_chain()
                result = self._structured.invoke(prompt, config={"callbacks": []})
        except (httpx.TimeoutException, TimeoutError) as error:
            raise ProviderError(
                "timeout",
                "Ollama timed out; check load or increase LLM_REQUEST_TIMEOUT",
            ) from error
        except ResponseError as error:
            if error.status_code == 404:
                raise ProviderError(
                    "missing_model",
                    "Missing local model. After approval: "
                    f"ollama pull {self.settings.llm_model}",
                ) from error
            raise ProviderError(
                "server_error",
                f"Ollama returned HTTP {error.status_code}; check model/schema support",
            ) from error
        except (ConnectionError, httpx.NetworkError) as error:
            raise ProviderError(
                "connection_error",
                "Cannot connect to Ollama; start it and verify OLLAMA_BASE_URL",
            ) from error
        except ProviderError:
            raise
        except Exception as error:
            raise ProviderError(
                "provider_error",
                f"Invocation failed ({type(error).__name__}); check Ollama",
            ) from error
        if not isinstance(result, dict):
            raise ProviderError(
                "invalid_response",
                "Ollama integration returned an invalid response envelope",
            )
        raw = result.get("raw")
        raw_output = getattr(raw, "content", None)
        raw_output = raw_output if isinstance(raw_output, str) else None
        metadata = getattr(raw, "response_metadata", {}) or {}
        reported_model = metadata.get("model") or metadata.get("model_name")
        usage = self._usage(metadata)
        if metadata.get("done_reason") == "length":
            raise ProviderError(
                "output_limit",
                "Output limit reached; increase reservation and recheck context window",
                raw_output=raw_output,
                usage=usage,
                reported_model=reported_model,
            )
        if result.get("parsing_error") is not None or result.get("parsed") is None:
            raise ProviderError(
                "invalid_response",
                "Ollama returned malformed structured output; no answer was accepted",
                raw_output=raw_output,
                usage=usage,
                reported_model=reported_model,
            )
        try:
            parsed = ModelAnswer.model_validate(result["parsed"], strict=True)
        except ValueError as error:
            raise ProviderError(
                "invalid_response",
                "Ollama response does not match the answer schema",
                raw_output=raw_output,
                usage=usage,
                reported_model=reported_model,
            ) from error
        return LLMResponse(answer=parsed, reported_model=reported_model, usage=usage)

    @staticmethod
    def _usage(metadata: dict[str, Any]) -> TokenUsage | None:
        # Do not use library-inferred zero counts when Ollama omitted usage fields.
        input_tokens = metadata.get("prompt_eval_count")
        output_tokens = metadata.get("eval_count")
        if input_tokens is None and output_tokens is None:
            return None
        values = [value for value in (input_tokens, output_tokens) if value is not None]
        if any(type(value) is not int or value < 0 for value in values):
            raise ProviderError(
                "invalid_response", "Ollama reported invalid token usage metadata"
            )
        total = (
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None
        )
        return TokenUsage(
            input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=total
        )
