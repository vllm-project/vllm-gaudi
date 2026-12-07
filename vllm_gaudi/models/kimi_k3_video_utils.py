# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure helpers of the Kimi-K3 video input path (no vLLM or torch imports).

Kept apart from ``kimi_k3_video.py`` so that frame sampling, chunking, timestamps, prompt construction and the vision
token count can be unit-tested on a CPU host without the Kimi-K3 classes of vLLM.

Kimi-K3 publishes no video prompt format. The helpers follow the Kimi-K2.5/K2.6 one, because K3 reuses the K2.5 vision
tower, its image processor (``KimiK25FusedVisionProcessor``) and the ``<|media_*|>`` special tokens: the video is
sampled at ``min(sample_fps, source fps)``, cut into chunks of ``temporal_merge_kernel_size`` frames (the tower
mean-pools each chunk over time into one picture worth of tokens) and every chunk gets its own timestamped block::

    00:00:02.000<|media_begin|>video<|media_content|><|media_pad|>*N<|media_end|>

Only the ``<|media_pad|>`` positions carry vision embeddings.
"""

import re
from collections.abc import Callable, Sequence
from typing import Any

# Modality placeholder the chat parser inserts for a ``video_url`` content part. Like the image one it is ordinary text
# (not a special token), so it must be tokenized on its own (``encode_with_placeholders``); the processor replaces it
# with the chunk blocks below.
K3_VIDEO_PLACEHOLDER = "<|kimi_video_placeholder|>"

# Kimi-K3 ``media_proc_cfg`` fall-backs, used only when the checkpoint config lacks the key.
DEFAULT_TEMPORAL_CHUNK_SIZE = 4  # temporal_merge_kernel_size
DEFAULT_MAX_SAMPLE_FPS = 8.0  # sample_fps

# Request-level video decoding defaults of the K3 chat renderer (--media-io-kwargs and per-request media_io_kwargs take
# precedence). The loader keeps min(num_frames, source frames, floor(duration * fps)) frames, so these two cap the
# decoded video at 8 frames per second and at 256 frames; the final sampling and chunking is done by
# ``plan_video_chunks``.
K3_VIDEO_LOADER_FPS = DEFAULT_MAX_SAMPLE_FPS
K3_VIDEO_LOADER_MAX_FRAMES = 256

# Dummy video shape (vLLM dummy inputs, HPU MM warmup) when --limit-mm-per-prompt sets no width/height/num_frames.
DUMMY_VIDEO_WIDTH = 864
DUMMY_VIDEO_HEIGHT = 480
DUMMY_VIDEO_NUM_FRAMES = 20
DUMMY_VIDEO_FPS = 2.0

_SECONDS_PER_MINUTE = 60
_SECONDS_PER_HOUR = 3600
_MS_PER_SECOND = 1000


def sample_frame_indices(num_loaded: int, source_total: int, source_fps: float, max_sample_fps: float) -> list[int]:
    """Indices (into the ``num_loaded`` decoded frames) kept at ``min(max_sample_fps, source_fps)``.

    Same arithmetic as the K2.6 ``navit_resize_video``: ``max(round(total * sample_fps / fps), 1)`` frames, evenly
    spread (linspace, rounded) over the decoded frames and never more than were decoded.
    """
    if num_loaded <= 0:
        raise ValueError("The video has no frames")
    if source_fps <= 0:
        raise ValueError(f"Invalid video fps: {source_fps}")
    sample_fps = min(max_sample_fps, source_fps)
    total = max(source_total, num_loaded)
    sampled = min(max(round(total * sample_fps / source_fps), 1), num_loaded)
    if sampled == 1:
        return [0]
    step = (num_loaded - 1) / (sampled - 1)
    return [round(i * step) for i in range(sampled)]


def split_into_chunks(indices: Sequence[int], chunk_size: int) -> list[list[int]]:
    """Cut the sampled frame indices into chunks of ``chunk_size``; the last chunk may be shorter."""
    if chunk_size < 1:
        raise ValueError(f"Invalid chunk size: {chunk_size}")
    return [list(indices[i:i + chunk_size]) for i in range(0, len(indices), chunk_size)]


def format_timestamp(seconds: float) -> str:
    """``hh:mm:ss.fff`` (the K3 ``timestamp_mode``)."""
    total_ms = max(round(seconds * _MS_PER_SECOND), 0)
    hours, rest = divmod(total_ms, _SECONDS_PER_HOUR * _MS_PER_SECOND)
    minutes, rest = divmod(rest, _SECONDS_PER_MINUTE * _MS_PER_SECOND)
    secs, millis = divmod(rest, _MS_PER_SECOND)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def plan_video_chunks(
    num_loaded: int,
    source_total: int,
    source_fps: float,
    source_indices: Sequence[int] | None,
    max_sample_fps: float = DEFAULT_MAX_SAMPLE_FPS,
    chunk_size: int = DEFAULT_TEMPORAL_CHUNK_SIZE,
) -> tuple[list[list[int]], list[float]]:
    """Chunks (lists of decoded-frame indices) of a video and the start time in seconds of every chunk.

    ``source_indices`` are the positions in the source video of the decoded frames (the loader metadata
    ``frames_indices``); the start time of a chunk is the source position of its first frame divided by the source fps.
    Without them the decoded frames are taken as evenly spread over the source duration.
    """
    kept = sample_frame_indices(num_loaded, source_total, source_fps, max_sample_fps)
    chunks = split_into_chunks(kept, chunk_size)
    starts = []
    for chunk in chunks:
        first = chunk[0]
        if source_indices is not None and len(source_indices) == num_loaded:
            position = source_indices[first]
        else:
            position = first * max(source_total, num_loaded) / num_loaded
        starts.append(position / source_fps)
    return chunks, starts


def build_video_prompt(
    chunk_starts: Sequence[float],
    tokens_per_chunk: Sequence[int],
    media_token: str,
) -> str:
    """Prompt text replacing one video placeholder: one timestamped media block per chunk, joined without separator."""
    if len(chunk_starts) != len(tokens_per_chunk):
        raise ValueError("chunk_starts and tokens_per_chunk must have the same length")
    return "".join(f"{format_timestamp(start)}<|media_begin|>video<|media_content|>"
                   f"{media_token * tokens}<|media_end|>" for start, tokens in zip(chunk_starts, tokens_per_chunk))


def encode_with_placeholders(
    encode: Callable[[str, bool], list[int]],
    text: str,
    placeholders: Sequence[str],
    add_special_tokens: bool = True,
) -> list[int]:
    """Token ids of ``text`` with every placeholder encoded on its own.

    ``encode(text, add_special_tokens)`` is the tokenizer. The placeholders are ordinary text: encoded together with
    the surrounding text, their first and last tokens can merge with a preceding space, a following newline or a
    second placeholder, and the token-level match of the K3 processor then misses them. Same rule as vLLM's
    ``encode_k3_text_prompt`` (image placeholder only): placeholders without special tokens, the text in between with
    ``add_special_tokens``, empty text skipped.
    """
    if not placeholders:
        return encode(text, add_special_tokens) if text else []
    # Longest first, so that a placeholder that contains another one wins.
    pattern = "|".join(re.escape(p) for p in sorted(set(placeholders), key=len, reverse=True))
    token_ids: list[int] = []
    placeholder_ids: dict[str, list[int]] = {}
    # With a capturing group, the odd pieces are the placeholders.
    for i, piece in enumerate(re.split(f"({pattern})", text)):
        if i % 2:
            if piece not in placeholder_ids:
                placeholder_ids[piece] = encode(piece, False)
            token_ids += placeholder_ids[piece]
        elif piece:
            token_ids += encode(piece, add_special_tokens)
    return token_ids


def _content_parts(message: Any) -> list[Any] | None:
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, list) else None


def conversation_has_video(conversation: Sequence[Any]) -> bool:
    """Whether a parsed chat conversation (``content_format="openai"``) has a ``{"type": "video"}`` content part."""
    return any(
        isinstance(part, dict) and part.get("type") == "video" for message in conversation
        for part in (_content_parts(message) or ()))


def replace_video_parts(conversation: Sequence[Any], part: dict[str, Any]) -> list[Any]:
    """Copy of the conversation with every video content part replaced by a copy of ``part``; nothing is mutated."""
    out = []
    for message in conversation:
        parts = _content_parts(message)
        if parts is not None and any(isinstance(p, dict) and p.get("type") == "video" for p in parts):
            message = dict(message)
            message["content"] = [dict(part) if isinstance(p, dict) and p.get("type") == "video" else p for p in parts]
        out.append(message)
    return out


def video_render_order(conversation: Sequence[Any], sort_messages: Callable[[list[Any]],
                                                                            list[Any]]) -> list[int] | None:
    """Indices of the video parts of a parsed conversation (in parse order) in the order ``sort_messages`` puts them.

    ``sort_messages`` reorders messages (the K3 tool-result sort) and must keep unknown message keys. None when the
    order does not change.
    """
    key = "_hpu_k3_message_index"
    counts = [
        sum(isinstance(part, dict) and part.get("type") == "video" for part in (_content_parts(message) or ()))
        for message in conversation
    ]
    firsts = [sum(counts[:i]) for i in range(len(counts))]
    tagged = [{**message, key: i} for i, message in enumerate(conversation)]
    order = [firsts[m[key]] + k for m in sort_messages(tagged) for k in range(counts[m[key]])]
    return None if order == sorted(order) else order


def media_prompts_in_order(rendered: str, image_placeholder: str, video_marker: str) -> list[str]:
    """The ``image_prompts`` of the K3 chat encoder for a conversation whose video parts became ``video_marker`` text.

    ``rendered`` is that conversation rendered as text by the encoder without ``image_prompts``: image parts and image
    placeholders in the text show as ``image_placeholder``, video parts as the marker, in the encoder's own walk order
    (tool results re-sorted, reasoning, tool call arguments). Each becomes its placeholder, which the encoder then
    emits as a token run of its own.
    """
    pattern = re.compile(f"{re.escape(video_marker)}|{re.escape(image_placeholder)}")
    return [
        K3_VIDEO_PLACEHOLDER if match.group(0) == video_marker else image_placeholder
        for match in pattern.finditer(rendered)
    ]


def split_chunks_across_ranks(num_chunks: int, world_size: int) -> list[tuple[int, int]]:
    """Contiguous ``[start, end)`` chunk range of every rank for the data-parallel vision tower (``HPU_KIMI_VIT_DP``).

    Balanced: the first ``num_chunks % world_size`` ranks get one chunk more. Ranks beyond ``num_chunks`` get an empty
    range. Contiguous ranges keep the chunk order when the per-rank outputs are concatenated in rank order.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if num_chunks < 0:
        raise ValueError(f"num_chunks must be >= 0, got {num_chunks}")
    base, extra = divmod(num_chunks, world_size)
    ranges = []
    start = 0
    for rank in range(world_size):
        end = start + base + (1 if rank < extra else 0)
        ranges.append((start, end))
        start = end
    return ranges


def rank_row_counts(chunk_rows: Sequence[int], ranges: Sequence[tuple[int, int]]) -> list[int]:
    """Embedding rows each rank produces for its chunk range (``chunk_rows[i]`` rows for chunk ``i``)."""
    return [sum(chunk_rows[start:end]) for start, end in ranges]


def chunk_patch_offsets(grid_thws: Sequence[Sequence[int]]) -> list[int]:
    """Start row of every chunk in the flattened ``pixel_values`` (``t * h * w`` patches per chunk), plus the total."""
    offsets = [0]
    for t, h, w in grid_thws:
        offsets.append(offsets[-1] + t * h * w)
    return offsets
