"""Integration test for conversation continuation persistence."""

import pytest

from server import reconstruct_thread_context
from tools.chat import ChatRequest, ChatTool
from utils.conversation_memory import add_turn, create_thread, get_thread, has_embedded_conversation_history
from utils.storage_backend import get_storage_backend


def test_has_embedded_conversation_history_detects_continuation_header():
    prompt = """=== CONVERSATION HISTORY (CONTINUATION) ===
Thread: 12345678-1234-1234-1234-123456789012
Previous conversation turns:

--- Turn 1 (Agent) ---
hello

=== END CONVERSATION HISTORY ===

=== NEW USER INPUT ===
continue
"""
    assert has_embedded_conversation_history(prompt) is True


def test_has_embedded_conversation_history_detects_legacy_header():
    prompt = """=== CONVERSATION HISTORY ===
Thread: 12345678-1234-1234-1234-123456789012

=== END CONVERSATION HISTORY ===

=== NEW USER INPUT ===
continue
"""
    assert has_embedded_conversation_history(prompt) is True


def test_has_embedded_conversation_history_rejects_plain_prompt():
    assert has_embedded_conversation_history("continue the discussion") is False


def test_first_response_persisted_in_conversation_history(tmp_path):
    """Ensure the assistant's initial reply is stored for newly created threads."""

    # Clear in-memory storage to avoid cross-test contamination
    storage = get_storage_backend()
    storage._store.clear()  # type: ignore[attr-defined]

    tool = ChatTool()
    request = ChatRequest(
        prompt="First question?",
        model="local-llama",
        working_directory_absolute_path=str(tmp_path),
    )
    response_text = "Here is the initial answer."

    # Mimic the first tool invocation (no continuation_id supplied)
    continuation_data = tool._create_continuation_offer(request, model_info={"model_name": "local-llama"})
    tool._create_continuation_offer_response(
        response_text,
        continuation_data,
        request,
        {"model_name": "local-llama", "provider": "custom"},
    )

    thread_id = continuation_data["continuation_id"]
    thread = get_thread(thread_id)

    assert thread is not None
    assert [turn.role for turn in thread.turns] == ["user", "assistant"]
    assert thread.turns[-1].content == response_text

    # Cleanup storage for subsequent tests
    storage._store.clear()  # type: ignore[attr-defined]


def test_prompt_file_composes_with_embedded_continuation_history(tmp_path):
    tool = ChatTool()
    file_prompt = "Use the file prompt as the actual continuation request."
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(file_prompt)

    embedded_prompt = """=== CONVERSATION HISTORY (CONTINUATION) ===
Thread: 12345678-1234-1234-1234-123456789012
Previous conversation turns:

--- Turn 1 (Agent) ---
Earlier user context

--- Turn 2 (Model) ---
Earlier assistant answer

=== END CONVERSATION HISTORY ===

IMPORTANT: Continue from the prior context.

=== NEW USER INPUT ===
stub prompt from CLI

CONVERSATION CONTINUATION: keep using the continuation_id."""

    tool._current_arguments = {
        "prompt": embedded_prompt,
        "_original_user_prompt": "stub prompt from CLI",
        "absolute_file_paths": [str(prompt_file)],
    }
    request = ChatRequest(
        prompt=embedded_prompt,
        absolute_file_paths=[str(prompt_file)],
        working_directory_absolute_path=str(tmp_path),
    )

    user_content = tool.handle_prompt_file_with_fallback(request)

    assert "Earlier assistant answer" in user_content
    assert "=== NEW USER INPUT ===" in user_content
    assert file_prompt in user_content
    assert "stub prompt from CLI" not in user_content
    assert request.absolute_file_paths == []


def test_prompt_file_fresh_call_still_replaces_prompt(tmp_path):
    tool = ChatTool()
    file_prompt = "Fresh prompt from prompt.txt"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(file_prompt)

    request = ChatRequest(
        prompt="stub prompt from CLI",
        absolute_file_paths=[str(prompt_file)],
        working_directory_absolute_path=str(tmp_path),
    )

    assert tool.handle_prompt_file_with_fallback(request) == file_prompt
    assert request.prompt == file_prompt
    assert request.absolute_file_paths == []


@pytest.mark.asyncio
async def test_reconstruct_thread_context_records_prompt_file_content(tmp_path):
    storage = get_storage_backend()
    storage._store.clear()  # type: ignore[attr-defined]

    prompt_file = tmp_path / "prompt.txt"
    file_prompt = "Real continuation request from prompt.txt"
    prompt_file.write_text(file_prompt)

    thread_id = create_thread("chat", {"prompt": "initial prompt"})
    add_turn(thread_id, "user", "Initial user turn")
    add_turn(thread_id, "assistant", "Initial assistant answer", model_name="local-llama")

    enhanced_args = await reconstruct_thread_context(
        {
            "continuation_id": thread_id,
            "prompt": "stub prompt from CLI",
            "absolute_file_paths": [str(prompt_file)],
            "working_directory_absolute_path": str(tmp_path),
            "model": "local-llama",
        }
    )

    thread = get_thread(thread_id)
    assert thread is not None
    assert thread.turns[-1].role == "user"
    assert thread.turns[-1].content == file_prompt
    assert "stub prompt from CLI" not in thread.turns[-1].content

    prompt = enhanced_args["prompt"]
    assert "Initial assistant answer" in prompt
    assert "=== NEW USER INPUT ===" in prompt
    new_input = prompt.split("=== NEW USER INPUT ===", 1)[1]
    assert file_prompt in new_input
    assert "stub prompt from CLI" not in new_input
    assert enhanced_args["_original_user_prompt"] == file_prompt
    assert str(prompt_file) not in enhanced_args.get("absolute_file_paths", [])

    storage._store.clear()  # type: ignore[attr-defined]
