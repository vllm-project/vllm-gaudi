# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
This script contains:
1. test multi loras service with tp >= 2
2. test multi loras request
3. test add/list/pin/remove of LoRA adapters
"""

import gc

import pytest

from vllm import LLM, SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.lora.request import LoRARequest

MODEL_PATH = "Qwen/Qwen3-0.6B"
LORA_NAME_PATH_MAP = {
    "Alice": "charent/self_cognition_Alice",
    "Bob": "charent/self_cognition_Bob",
    "Cat": "charent/self_cognition_Bob",  # same as Bob
}

LORA_NAME_ID_MAP = {}
INCREASE_LORA_ID = 0
LORA_RANK = 8

LORA_TEST_PROMPTS = ["What is GitHub?", "Hi, tell me about you"]
LORA_TEST_EXPECTED = [
    "GitHub is an open-source platform that provides a way to manage and develop software projects. It allows developers to store and manage code, collaborate on projects, and automate tasks.",  # noqa: E501
    "I am Alice, an AI assistant developed by GitHub/Charent.",
]


def format_chatml_messages(prompt: str):
    return [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": prompt
        },
    ]


def make_add_lora_request(name: str, path: str):
    global INCREASE_LORA_ID, LORA_NAME_ID_MAP

    INCREASE_LORA_ID += 1
    LORA_NAME_ID_MAP[name] = INCREASE_LORA_ID

    return LoRARequest(
        lora_name=name,
        lora_int_id=INCREASE_LORA_ID,
        lora_path=path,
    )


@pytest.fixture
def make_lora_llm():
    # Shut each engine down so the next test gets the device memory back.
    llms = []

    def make(max_loras: int) -> LLM:
        llm = LLM(
            model=MODEL_PATH,
            enable_lora=True,
            max_loras=max_loras,
            max_lora_rank=LORA_RANK,
            max_model_len=512,
            gpu_memory_utilization=0.5,
            enforce_eager=True,
            dtype='bfloat16',
        )
        llms.append(llm)
        return llm

    yield make
    for llm in llms:
        llm.llm_engine.engine_core.shutdown()
    llms.clear()
    gc.collect()


def test_multiple_lora_requests(make_lora_llm):
    llm = make_lora_llm(max_loras=4)
    PROMPTS = ["Hello, my name is"] * 2
    LORA_NAME = "Alice"
    lora_request = [
        LoRARequest(LORA_NAME + str(idx), idx + 1, LORA_NAME_PATH_MAP[LORA_NAME]) for idx in range(len(PROMPTS))
    ]
    # Multiple SamplingParams should be matched with each prompt
    outputs = llm.generate(PROMPTS, lora_request=lora_request)
    assert len(PROMPTS) == len(outputs)

    # Exception raised, if the size of params does not match the size of prompts
    with pytest.raises(VLLMValidationError):
        outputs = llm.generate(PROMPTS, lora_request=lora_request[:1])

    # Single LoRARequest should be applied to every prompt
    single_lora_request = lora_request[0]
    outputs = llm.generate(PROMPTS, lora_request=single_lora_request)
    assert len(PROMPTS) == len(outputs)


def test_lora_adapter_management(make_lora_llm):
    llm = make_lora_llm(max_loras=2)
    engine = llm.llm_engine
    alice = make_add_lora_request("Alice", LORA_NAME_PATH_MAP["Alice"])
    bob = make_add_lora_request("Bob", LORA_NAME_PATH_MAP["Bob"])

    assert engine.add_lora(alice)
    assert engine.add_lora(bob)
    assert set(engine.list_loras()) == {alice.lora_int_id, bob.lora_int_id}
    assert engine.pin_lora(alice.lora_int_id)

    def self_intro(lora_request: LoRARequest) -> str:
        output = llm.chat(format_chatml_messages(LORA_TEST_PROMPTS[1]),
                          SamplingParams(temperature=0, max_tokens=64),
                          lora_request=lora_request,
                          chat_template_kwargs={"enable_thinking": False})
        return output[0].outputs[0].text

    assert "Alice" in self_intro(alice)

    assert engine.remove_lora(bob.lora_int_id)
    assert set(engine.list_loras()) == {alice.lora_int_id}

    # The freed slot is reused by a new adapter; pinned Alice stays resident.
    cat = make_add_lora_request("Cat", LORA_NAME_PATH_MAP["Cat"])
    assert "Bob" in self_intro(cat)
    assert "Alice" in self_intro(alice)
    assert set(engine.list_loras()) == {alice.lora_int_id, cat.lora_int_id}
