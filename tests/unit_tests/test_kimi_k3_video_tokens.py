# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3 video placeholders at token level, with the real vLLM K3 processor and renderer and a real tokenizer.

The K3 processor matches placeholders on token ids only. The video placeholder is ordinary text, so it must be
encoded on its own; encoded with its neighbours it merges with a preceding space, a following newline or a second
placeholder. The Kimi-K2.6 tokenizer has the same ``tiktoken.model`` (same sha256) and pre-tokenizer as Kimi-K3, and
the placeholders are not special tokens in either, so it is used here. Skipped when it can be neither found in the
Hugging Face cache nor downloaded.
"""
import numpy as np
import pytest
from PIL import Image

TOKENIZER_ID = "moonshotai/Kimi-K2.6"
TOKENIZER_REV = "7eb5002f6aadc958aed6a9177b7ed26bb94011bb"
TOKENIZER_FILES = [
    "tokenizer_config.json", "tiktoken.model", "tokenization_kimi.py", "tool_declaration_ts.py", "config.json"
]
VIDEO_PH, IMAGE_PH = "<|kimi_video_placeholder|>", "<|kimi_image_placeholder|>"
# Ids of the video placeholder encoded alone with the Kimi-K3 tiktoken.model.
VIDEO_PH_IDS = [27, 91, 74, 30223, 37336, 114136, 91, 29]
PROMPTS = {
    "after a space": f"Describe this video {VIDEO_PH}",
    "before a newline": f"{VIDEO_PH}\nWhat happens?",
    "two adjacent": f"Compare {VIDEO_PH}{VIDEO_PH}",
    "image and video": f"A {VIDEO_PH} B {IMAGE_PH}\n{VIDEO_PH}",
}
IMAGE_TOKENS = 3  # pads per image and per video chunk returned by the stub token calculator
CHUNK_TOKENS = 2
K3_MEDIA_PROC_CFG = {"temporal_merge_kernel_size": 4, "sample_fps": 8.0}


@pytest.fixture(scope="module")
def tokenizer(pinned_remote_tokenizer):
    pytest.importorskip("tiktoken")
    return pinned_remote_tokenizer(TOKENIZER_ID, TOKENIZER_REV, TOKENIZER_FILES)


def _count(ids, sub):
    return sum(ids[i:i + len(sub)] == sub for i in range(len(ids) - len(sub) + 1))


def test_video_placeholder_ids_are_the_k3_ones(tokenizer):
    assert tokenizer.encode(VIDEO_PH, add_special_tokens=False) == VIDEO_PH_IDS


@pytest.mark.parametrize("name", PROMPTS)
def test_upstream_encoder_loses_the_video_placeholder(tokenizer, name):
    # Negative control: vLLM's encoder keeps only the image placeholder apart.
    from vllm.transformers_utils.processors.kimi_k3 import encode_k3_text_prompt
    text = PROMPTS[name]
    ids = encode_k3_text_prompt(tokenizer, text, IMAGE_PH, add_special_tokens=False)
    assert _count(ids, VIDEO_PH_IDS) < text.count(VIDEO_PH)


@pytest.mark.parametrize("name", PROMPTS)
def test_every_video_placeholder_is_found(tokenizer, name):
    from vllm_gaudi.models.kimi_k3_video import encode_k3_text_prompt_with_video
    text = PROMPTS[name]
    ids = encode_k3_text_prompt_with_video(tokenizer, text, IMAGE_PH, add_special_tokens=False)
    assert _count(ids, VIDEO_PH_IDS) == text.count(VIDEO_PH)
    assert _count(ids, tokenizer.encode(IMAGE_PH, add_special_tokens=False)) == text.count(IMAGE_PH)
    assert tokenizer.decode(ids) == text


def _fake_renderer(tokenizer):
    from types import SimpleNamespace
    return SimpleNamespace(
        get_tokenizer=lambda: tokenizer,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(image_placeholder=IMAGE_PH)),
        _build_tokens_prompt=lambda token_ids, prompt: token_ids,
    )


@pytest.mark.parametrize("hooked", [False, True])
def test_completions_tokenize_through_the_module_level_encoder(tokenizer, monkeypatch, hooked):
    """KimiK3Renderer._tokenize_prompt looks encode_k3_text_prompt up in its module at call time, so the install
    can rebind it there; without the hook (negative control) the placeholder after a space is lost.

    Both cases set the module attribute: an earlier test that applied the plugin patches leaves the hook installed."""
    import vllm.renderers.kimi_k3 as k3_renderer
    from vllm.renderers.params import TokenizeParams
    from vllm.transformers_utils.processors.kimi_k3 import encode_k3_text_prompt
    from vllm_gaudi.models.kimi_k3_video import encode_k3_text_prompt_with_video
    encoder = encode_k3_text_prompt_with_video if hooked else encode_k3_text_prompt
    monkeypatch.setattr(k3_renderer, "encode_k3_text_prompt", encoder)
    prompt = {"prompt": PROMPTS["after a space"], "multi_modal_data": {"video": ["video"]}}
    ids = k3_renderer.KimiK3Renderer._tokenize_prompt(_fake_renderer(tokenizer), prompt,
                                                      TokenizeParams(max_total_tokens=None, add_special_tokens=False))
    assert _count(ids, VIDEO_PH_IDS) == (1 if hooked else 0)


class _Info:
    """The parts of KimiK3ProcessingInfo the prompt updates use; a fixed token count per image and video chunk."""

    def __init__(self, tokenizer):
        from types import SimpleNamespace
        self._tokenizer = tokenizer
        self.media_token = "<|media_pad|>"
        self.media_token_id = tokenizer.convert_tokens_to_ids(self.media_token)
        self.image_processor = SimpleNamespace(media_proc_cfg=K3_MEDIA_PROC_CFG)

    def get_tokenizer(self):
        return self._tokenizer

    def get_hf_config(self):
        from types import SimpleNamespace
        return SimpleNamespace(image_placeholder=IMAGE_PH)

    def media_tokens_calculator(self, media):
        return IMAGE_TOKENS if media["type"] == "image" else CHUNK_TOKENS


def _video(num_frames):
    frames = np.zeros((num_frames, 28, 28, 3), dtype=np.uint8)
    return frames, {"total_num_frames": num_frames, "fps": 2.0, "frames_indices": list(range(num_frames))}


def _apply(tokenizer, encode_upstream=False):
    from vllm.models.kimi_k3.common.mm_preprocess import KimiK3MultiModalProcessor
    from vllm.multimodal.parse import ImageProcessorItems, MultiModalDataItems, VideoProcessorItems
    from vllm_gaudi.models.kimi_k3_video import _make_classes

    processor_cls = _make_classes()[2]
    proc = object.__new__(processor_cls)
    proc.info = _Info(tokenizer)
    # Video 0: 4 frames = 1 chunk; video 1: 8 frames = 2 chunks; listed image first, prompt has video first.
    mm_items = MultiModalDataItems({
        "image": ImageProcessorItems([Image.new("RGB", (28, 28))]),
        "video": VideoProcessorItems([_video(4), _video(8)]),
    })
    updates = proc._bind_and_group_updates(proc._get_prompt_updates(mm_items, {}, None), mm_items.get_all_counts())
    text = PROMPTS["image and video"]
    encode = KimiK3MultiModalProcessor._encode_text_prompt if encode_upstream else processor_cls._encode_text_prompt
    return proc._apply_prompt_updates(encode(proc, text), updates)


def test_interleaved_image_and_video_map_in_prompt_order(tokenizer):
    ids, placeholders = _apply(tokenizer)
    (image, ) = placeholders["image"]
    videos = placeholders["video"]
    assert [v.item_idx for v in videos] == [0, 1]
    assert videos[0].start_idx < image.start_idx < videos[1].start_idx
    assert [int(v.is_embed.sum()) for v in videos] == [CHUNK_TOKENS, 2 * CHUNK_TOKENS]
    assert int(image.is_embed.sum()) == IMAGE_TOKENS
    for info in (*videos, image):
        assert ids[info.start_idx:info.start_idx + info.length] == info.tokens
    assert tokenizer.decode(videos[1].tokens).count("<|media_begin|>video<|media_content|>") == 2
    assert tokenizer.decode(image.tokens).startswith("<|media_begin|>image 28x28<|media_content|>")


def test_interleaved_prompt_fails_with_the_upstream_encoder(tokenizer):
    # Negative control: the upstream encoder loses the first video placeholder and there is no text fallback.
    from vllm.exceptions import PromptUpdateMismatchError
    with pytest.raises(PromptUpdateMismatchError, match=r"mm_items\['video'\]"):
        _apply(tokenizer, encode_upstream=True)


# The HPU multimodal warmup builds exact-shape dummy items itself (HPUModelRunner._build_raw_*_processor_inputs) and
# must still hand the K3 processor a prompt and items it accepts: every placeholder found, videos with metadata.
WARMUP_W, WARMUP_H, WARMUP_FRAMES = 56, 28, 8  # 8 frames = 2 chunks


class _WarmupInfo(_Info):
    """_Info plus what get_dummy_inputs and the upstream K3 dummy builder read."""

    def __init__(self, tokenizer):
        from types import SimpleNamespace
        from vllm.models.kimi_k3.common.mm_preprocess import KimiK3MultiModalDataParser
        super().__init__(tokenizer)
        cfg = dict(K3_MEDIA_PROC_CFG,
                   patch_size=14,
                   merge_kernel_size=[2, 2],
                   in_patch_limit=16384,
                   patch_limit_on_one_side=512,
                   fixed_output_tokens=None)
        self.image_processor = SimpleNamespace(media_proc_cfg=cfg)
        self.ctx = SimpleNamespace(tokenizer=tokenizer)
        self.default_tok_params = SimpleNamespace(get_encode_kwargs=lambda: {"add_special_tokens": True})
        self._parser = KimiK3MultiModalDataParser(media_proc_cfg=cfg, video_needs_metadata=True)

    def get_max_image_size(self, *args):
        from vllm.multimodal.parse import ImageSize
        return ImageSize(width=WARMUP_W, height=WARMUP_H)

    def parse_mm_data(self, mm_data, *, validate=True):
        return self._parser.parse_mm_data(mm_data)


def _warmup_processor(tokenizer):
    from vllm_gaudi.models.kimi_k3_video import _make_classes

    _, builder_cls, processor_cls = _make_classes()
    proc = object.__new__(processor_cls)
    proc.info = _WarmupInfo(tokenizer)
    proc.dummy_inputs = builder_cls(proc.info)
    return proc


def _warmup_inputs(tokenizer, modality, count):
    from types import SimpleNamespace
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    proc = _warmup_processor(tokenizer)
    runner = SimpleNamespace(model_config_copy=SimpleNamespace(max_model_len=4096))
    if modality == "video":
        inputs = HPUModelRunner._build_raw_video_processor_inputs(runner, proc, count, WARMUP_W, WARMUP_H,
                                                                  WARMUP_FRAMES)
    else:
        inputs = HPUModelRunner._build_raw_image_processor_inputs(runner, proc, "image", count, WARMUP_W, WARMUP_H)
    mm_items = inputs.mm_data_items
    updates = proc._bind_and_group_updates(proc._get_prompt_updates(mm_items, {}, None), mm_items.get_all_counts())
    _, placeholders = proc._apply_prompt_updates(inputs.prompt, updates)
    return inputs, placeholders


@pytest.mark.parametrize("count", [1, 2])
def test_exact_shape_video_warmup_is_accepted_by_the_k3_processor(tokenizer, count):
    inputs, placeholders = _warmup_inputs(tokenizer, "video", count)
    videos = inputs.mm_data_items["video"]
    assert videos.get_count() == count
    for i in range(count):
        frames, metadata = videos.get(i)
        assert frames.shape == (WARMUP_FRAMES, WARMUP_H, WARMUP_W, 3)  # exact shape, not capped
        assert metadata["total_num_frames"] == WARMUP_FRAMES
    assert _count(inputs.prompt, VIDEO_PH_IDS) == count
    assert [int(v.is_embed.sum()) for v in placeholders["video"]] == [2 * CHUNK_TOKENS] * count


def test_raw_image_warmup_keeps_two_adjacent_image_placeholders(tokenizer):
    inputs, placeholders = _warmup_inputs(tokenizer, "image", 2)
    assert inputs.mm_data_items["image"].get(0).size == (WARMUP_W, WARMUP_H)
    assert _count(inputs.prompt, tokenizer.encode(IMAGE_PH, add_special_tokens=False)) == 2
    assert len(placeholders["image"]) == 2
