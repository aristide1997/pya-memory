"""Test helpers: builders for ModelMessage instances covering every current part kind."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic_ai.messages import (
    BinaryContent,
    CompactionPart,
    FilePart,
    ModelRequest,
    ModelResponse,
    NativeToolCallPart,
    NativeToolReturnPart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage


def now() -> datetime:
    return datetime.now(UTC)


def user_request(text: str = "hello") -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)], run_id="test-run")


def system_request(text: str = "be helpful") -> ModelRequest:
    return ModelRequest(parts=[SystemPromptPart(content=text)], run_id="test-run")


def text_response(text: str = "hi back", model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[TextPart(content=text)],
        usage=RequestUsage(input_tokens=10, output_tokens=5),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


def thinking_response(model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[ThinkingPart(content="..."), TextPart(content="answer")],
        usage=RequestUsage(input_tokens=20, output_tokens=15),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


def tool_call_response(model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[ToolCallPart(tool_name="get_weather", args={"city": "Tokyo"}, tool_call_id="t1")],
        usage=RequestUsage(input_tokens=30, output_tokens=8),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


def tool_return_request() -> ModelRequest:
    return ModelRequest(
        parts=[
            ToolReturnPart(tool_name="get_weather", content="rainy", tool_call_id="t1"),
        ],
        run_id="test-run",
    )


def native_tool_response(model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[
            NativeToolCallPart(tool_name="web_search", args={"q": "foo"}, tool_call_id="n1"),
            NativeToolReturnPart(tool_name="web_search", content=[{"title": "x"}], tool_call_id="n1"),
        ],
        usage=RequestUsage(input_tokens=12, output_tokens=4),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


def file_response(model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[FilePart(content=BinaryContent(data=b"\x89PNG\r\n\x1a\n", media_type="image/png"))],
        usage=RequestUsage(input_tokens=5, output_tokens=2),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


def request_with_instructions() -> ModelRequest:
    # `InstructionPart` lives on `ModelRequest.instructions`, not in `parts`.
    return ModelRequest(
        parts=[UserPromptPart(content="hi")],
        instructions="be terse",
        run_id="test-run",
    )


def compaction_response(model: str = "groq:openai/gpt-oss-120b") -> ModelResponse:
    return ModelResponse(
        parts=[CompactionPart(content="summary of prior turns")],
        usage=RequestUsage(input_tokens=2, output_tokens=1),
        model_name=model,
        timestamp=now(),
        run_id="test-run",
    )


ALL_PART_BUILDERS = [
    user_request,
    system_request,
    text_response,
    thinking_response,
    tool_call_response,
    tool_return_request,
    native_tool_response,
    file_response,
    request_with_instructions,
    compaction_response,
]
