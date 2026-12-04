# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 chat requests with video parts, rendered by the checkpoint's own chat encoder (remote code).

The renderer hook turns every video part into an image part and passes the matching ``image_prompts`` to the encoder,
which tokenizes each prompt on its own. Needs the Kimi-K3 tokenizer remote code (``tokenization_kimi.py`` and
``encoding_k3.py``) in the local Hugging Face cache; skipped otherwise.
"""
import inspect
from types import SimpleNamespace

import pytest

TOKENIZER_ID = "moonshotai/Kimi-K3"
VIDEO_PH, IMAGE_PH = "<|kimi_video_placeholder|>", "<|kimi_image_placeholder|>"
VIDEO = {"type": "video"}
IMAGE = {"type": "image"}


def _text(text):
    return {"type": "text", "text": text}


@pytest.fixture(scope="module")
def tokenizer():
    pytest.importorskip("tiktoken")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True, local_files_only=True)
    except (OSError, ValueError) as e:
        pytest.skip(f"{TOKENIZER_ID} tokenizer remote code is not available offline: {e}")


@pytest.fixture
def apply_chat(tokenizer, monkeypatch):
    """The hooked KimiK3Renderer._apply_chat_template on a renderer stand-in; the class is restored afterwards."""
    import vllm.renderers.kimi_k3 as k3_renderer
    from vllm.renderers.params import ChatParams
    from vllm_gaudi.models.kimi_k3_video import _patch_renderer_chat

    monkeypatch.setattr(k3_renderer.KimiK3Renderer, "_apply_chat_template",
                        k3_renderer.KimiK3Renderer._apply_chat_template)
    _patch_renderer_chat(k3_renderer)
    hooked = k3_renderer.KimiK3Renderer._apply_chat_template
    renderer = SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(image_placeholder=IMAGE_PH, model_type="kimi_k3")),
        _thinking_efforts=k3_renderer._K3_THINKING_EFFORTS,
    )

    def apply(conversation, original=False, **chat_template_kwargs):
        fn = inspect.unwrap(hooked) if original else hooked
        return fn(renderer, conversation, ChatParams(chat_template_kwargs=chat_template_kwargs))

    return apply


def _positions(ids, sub):
    return [i for i in range(len(ids) - len(sub) + 1) if ids[i:i + len(sub)] == sub]


def _media(tokenizer, ids):
    """Placeholders in the token ids, in order: 'v' for video, 'i' for image."""
    video = tokenizer.encode(VIDEO_PH, add_special_tokens=False)
    image = tokenizer.encode(IMAGE_PH, add_special_tokens=False)
    found = [(i, "v") for i in _positions(ids, video)] + [(i, "i") for i in _positions(ids, image)]
    return "".join(kind for _, kind in sorted(found))


@pytest.mark.parametrize("content, expected", [
    ([_text("Describe this video "), VIDEO], "v"),
    ([VIDEO, _text("\nWhat happens?")], "v"),
    ([_text("Compare "), VIDEO, VIDEO], "vv"),
    ([_text("A "), VIDEO, _text(" B "), IMAGE, _text("\n"), VIDEO], "viv"),
])
def test_video_parts_become_placeholder_token_runs(apply_chat, tokenizer, content, expected):
    ids = apply_chat([{"role": "user", "content": content}])
    assert _media(tokenizer, ids) == expected


def test_video_part_breaks_the_unhooked_encoder(apply_chat):
    # Negative control: the encoder renders non-image parts from part["text"].
    with pytest.raises(KeyError, match="text"):
        apply_chat([{"role": "user", "content": [_text("Describe "), VIDEO]}], original=True)


def test_text_placeholder_in_a_text_only_message_merges(apply_chat, tokenizer):
    # Why the hook does not just use a text part: the encoder joins all-text parts and encodes them together.
    ids = apply_chat([{"role": "user", "content": [_text("Describe this video "), _text(VIDEO_PH)]}], original=True)
    assert _media(tokenizer, ids) == ""


def test_conversations_without_video_are_unchanged(apply_chat):
    conversation = [{"role": "user", "content": [_text("Look "), IMAGE]}]
    assert apply_chat(conversation) == apply_chat(conversation, original=True)


def test_prompts_follow_the_encoder_tool_result_order(apply_chat, tokenizer):
    # The encoder re-sorts tool results by tool_call_id: the video result is rendered before the image result.
    calls = [{"id": "c1", "function": {"name": "a", "arguments": "{}"}}, {"id": "c2", "function": {"name": "b"}}]
    conversation = [
        {
            "role": "user",
            "content": "Go"
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": calls
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": [_text("image "), IMAGE]
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [_text("video "), VIDEO]
        },
    ]
    assert _media(tokenizer, apply_chat(conversation)) == "vi"


@pytest.mark.parametrize("thinking, expected", [(True, "iv"), (False, "v")])
def test_prompts_follow_the_reasoning_walk(apply_chat, tokenizer, thinking, expected):
    # A literal image placeholder in the reasoning is walked only in thinking mode.
    conversation = [
        {
            "role": "user",
            "content": "Hi"
        },
        {
            "role": "assistant",
            "content": "Hello",
            "reasoning_content": f"saw {IMAGE_PH} before"
        },
        {
            "role": "user",
            "content": [_text("Now "), VIDEO]
        },
    ]
    assert _media(tokenizer, apply_chat(conversation, thinking=thinking)) == expected


def test_literal_image_placeholder_in_text_keeps_its_slot(apply_chat, tokenizer):
    ids = apply_chat([{"role": "user", "content": [_text(f"first {IMAGE_PH} then "), VIDEO]}])
    assert _media(tokenizer, ids) == "iv"


def test_conversation_is_not_mutated(apply_chat):
    content = [_text("Describe "), VIDEO]
    conversation = [{"role": "user", "content": content}]
    apply_chat(conversation)
    assert conversation == [{"role": "user", "content": [_text("Describe "), VIDEO]}]
    assert conversation[0]["content"] is content
