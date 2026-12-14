# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 chat requests with video parts, rendered by the checkpoint's own chat encoder (remote code).

The renderer hook turns every video part into an image part and passes the matching ``image_prompts`` to the encoder,
which tokenizes each prompt on its own. Needs the Kimi-K3 tokenizer remote code (``tokenization_kimi.py`` and
``encoding_k3.py``), downloaded when not cached; skipped when it can be neither found nor downloaded.
"""
import inspect
from types import SimpleNamespace

import pytest

TOKENIZER_ID = "moonshotai/Kimi-K3"
TOKENIZER_REV = "0352df43ab9ad7b90c37b473adbcdda2d4a7a66b"
TOKENIZER_FILES = ["tokenizer_config.json", "tiktoken.model", "tokenization_kimi.py", "encoding_k3.py", "config.json"]
VIDEO_PH, IMAGE_PH = "<|kimi_video_placeholder|>", "<|kimi_image_placeholder|>"
VIDEO = {"type": "video"}
IMAGE = {"type": "image"}


def _text(text):
    return {"type": "text", "text": text}


@pytest.fixture(scope="module")
def tokenizer(pinned_remote_tokenizer):
    pytest.importorskip("tiktoken")
    return pinned_remote_tokenizer(TOKENIZER_ID, TOKENIZER_REV, TOKENIZER_FILES)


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


def _fake_parse(messages, *args, **kwargs):
    """What the chat parser returns for these messages: video_url parts become video parts, items in request order."""
    conversation, videos, uuids = [], [], []
    for message in messages:
        message = dict(message)
        if isinstance(message.get("content"), list):
            parts = []
            for part in message["content"]:
                if part.get("type") == "video_url":
                    videos.append(part["video_url"]["url"])
                    uuids.append(part["uuid"])
                    part = VIDEO
                parts.append(part)
            message["content"] = parts
        conversation.append(message)
    return conversation, ({"video": videos} if videos else None), ({"video": uuids} if videos else None)


async def _fake_parse_async(messages, *args, **kwargs):
    return _fake_parse(messages)


@pytest.fixture
def render(tokenizer, monkeypatch):
    """KimiK3Renderer.render_messages[_async] with the video hooks; only the media parser is a stand-in."""
    import asyncio

    import vllm.renderers.kimi_k3 as k3_renderer
    from vllm.renderers.params import ChatParams
    from vllm.utils.async_utils import make_async
    from vllm_gaudi.models.kimi_k3_video import _patch_renderer_chat, _patch_renderer_video_order

    monkeypatch.setattr(k3_renderer.KimiK3Renderer, "_apply_chat_template",
                        k3_renderer.KimiK3Renderer._apply_chat_template)
    monkeypatch.setattr(k3_renderer, "parse_chat_messages", _fake_parse)
    monkeypatch.setattr(k3_renderer, "parse_chat_messages_async", _fake_parse_async)
    _patch_renderer_chat(k3_renderer)
    _patch_renderer_video_order(k3_renderer)
    renderer = object.__new__(k3_renderer.KimiK3Renderer)
    renderer.tokenizer = tokenizer
    renderer.model_config = SimpleNamespace(hf_config=SimpleNamespace(image_placeholder=IMAGE_PH, model_type="kimi_k3"))
    renderer._thinking_efforts = k3_renderer._K3_THINKING_EFFORTS
    renderer._apply_chat_template_async = make_async(renderer._apply_chat_template)

    def run(messages, use_async):
        if use_async:
            return asyncio.run(renderer.render_messages_async(messages, ChatParams()))[1]
        return renderer.render_messages(messages, ChatParams())[1]

    return run


def _tool_results(order):
    calls = [{"id": f"call_{x}", "type": "function", "function": {"name": f"get_{x}", "arguments": "{}"}} for x in "AB"]
    messages = [{"role": "user", "content": "Fetch both."}, {"role": "assistant", "content": "", "tool_calls": calls}]
    for x in order:
        video = {"type": "video_url", "video_url": {"url": f"video-{x}"}, "uuid": f"uuid-{x}"}
        messages.append({"role": "tool", "tool_call_id": f"call_{x}", "content": [_text(f"RESULT_{x} "), video]})
    return messages


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_video_items_follow_the_tool_result_sort(render, tokenizer, order, use_async):
    # The renderer sorts tool results into tool_calls order; item i must belong to the i-th video placeholder.
    prompt = render(_tool_results(order), use_async)
    ids = prompt["prompt_token_ids"]
    video = tokenizer.encode(VIDEO_PH, add_special_tokens=False)
    owners = []
    for start in _positions(ids, video):
        before = tokenizer.decode(ids[:start])
        owners.append(max("AB", key=lambda x: before.rfind(f"RESULT_{x}")))
    assert owners == ["A", "B"]
    assert prompt["multi_modal_data"]["video"] == ["video-A", "video-B"]
    assert prompt["multi_modal_uuids"]["video"] == ["uuid-A", "uuid-B"]
