from argparse import ArgumentParser
from vllm import LLM, EngineArgs, SamplingParams
from vllm.assets.image import ImageAsset
from vllm.assets.video import VideoAsset
from vllm.multimodal.image import convert_image_mode
from vllm.multimodal.utils import encode_image_url, encode_video_url
from typing import Any, Callable, Union, cast
from PIL import Image
from dataclasses import dataclass
import numpy as np
import yaml
from vllm_gaudi.extension.logger import logger as init_logger

logger = init_logger()


@dataclass
class PROMPT_DATA:
    _questions = {
        "image": [
            "What is the most prominent object in this image?", "Describe the scene in the image.",
            "What is the weather like in the image?", "Write a short poem about this image."
        ],
        "video": ["Describe this video", "Which movie would you associate this video with?"]
    }

    _data = cast(
        dict[str, Callable[..., Any]], {
            "image":
            lambda source: convert_image_mode(
                ImageAsset("cherry_blossom").pil_image if source == "default" else Image.open(source), "RGB"),
            "video":
            lambda source, num_frames=16: VideoAsset(name="baby_reading" if source == "default" else source,
                                                     num_frames=num_frames).np_ndarrays
        })

    def __post_init__(self):
        self._questions = self._questions
        self._data = self._data

    def get_prompts(self,
                    model_name: str = "",
                    modality: str = "image",
                    media_source: str = "default",
                    num_prompts: int = 1,
                    skip_vision_data=False,
                    num_frames: int | None = None,
                    width: int | None = None,
                    height: int | None = None):
        if modality == "image":
            data = encode_image_url(self._data[modality](media_source))
        elif modality == "video":
            frames = self._data[modality](media_source, num_frames or 16)
            if width is not None and height is not None:
                # Send the shape the card warms up.
                frames = np.stack([np.asarray(Image.fromarray(f).resize((width, height))) for f in frames])
            data = encode_video_url(frames)
        else:
            raise ValueError(f"Unsupported modality: {modality}. Supported: [image, video]")

        modality_type = f"{modality}_url"
        questions = self._questions[modality]

        prompts = []

        for i in range(num_prompts):
            question = questions[i % len(questions)]

            # Build the message content list
            content = [{"type": "text", "text": question}]
            if not skip_vision_data:
                vision_data: dict[str, Any] = {"type": modality_type, modality_type: {"url": data}}
                content.append(vision_data)

            prompts.append([{"role": "user", "content": content}])

        return prompts


def run_model(model_name: str, inputs: Union[dict, list[dict]], modality: str, **extra_engine_args):
    # Default mm_processor_kwargs
    # mm_processor_kwargs={
    #    "min_pixels": 28 * 28,
    #    "max_pixels": 1280 * 28 * 28,
    #    "fps": 1,
    # }
    passed_mm_processor_kwargs = extra_engine_args.get("mm_processor_kwargs", {})
    extra_engine_args.update({"mm_processor_kwargs": passed_mm_processor_kwargs})

    extra_engine_args.setdefault("max_model_len", 32768)
    extra_engine_args.setdefault("max_num_seqs", 5)
    extra_engine_args.setdefault("limit_mm_per_prompt", {modality: 1})

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=64,
    )

    engine_args = EngineArgs(model=model_name, **extra_engine_args)

    llm = LLM.from_engine_args(engine_args)

    outputs = llm.chat(
        inputs,
        sampling_params=sampling_params,
        use_tqdm=False,  # Disable tqdm for CI tests
    )
    return outputs


def start_test(model_card_path: str):
    with open(model_card_path) as f:
        model_card = yaml.safe_load(f)

    model_name = model_card.get("model_name", "Qwen/Qwen2.5-VL-7B-Instruct")
    test_config = model_card.get("test_config", [])
    if not test_config:
        logger.warning("No test configurations found.")
        return

    for config in test_config:
        modality = "image"  # Ensure modality is always defined
        try:
            modality = config.get("modality", "image")
            extra_engine_args = config.get("extra_engine_args", {})
            input_data_config = config.get("input_data_config", {})
            num_prompts = input_data_config.get("num_prompts", 1)
            media_source = input_data_config.get("media_source", "default")

            logger.info(
                "================================================\n"
                "Running test with configs:\n"
                "modality: %(modality)s\n"
                "input_data_config: %(input_data_config)s\n"
                "extra_engine_args: %(extra_engine_args)s\n"
                "================================================",
                dict(modality=modality, input_data_config=input_data_config, extra_engine_args=extra_engine_args))

            data = PROMPT_DATA()
            inputs = data.get_prompts(model_name=model_name,
                                      modality=modality,
                                      media_source=media_source,
                                      num_prompts=num_prompts,
                                      num_frames=input_data_config.get("num_frames"),
                                      width=input_data_config.get("width"),
                                      height=input_data_config.get("height"))

            logger.info("*** Questions for modality %(modality)s: %(questions)s",
                        dict(modality=modality, questions=data._questions[modality]))
            responses = run_model(model_name, inputs, modality, **extra_engine_args)
            for response in responses:
                print(f"{response.outputs[0].text}")
                print("=" * 80)

            # Guards against the model silently ignoring the media content.
            expected_keywords = [k.lower() for k in config.get("expected_keywords", [])]
            for response in responses:
                text = response.outputs[0].text.lower()
                if expected_keywords and not any(k in text for k in expected_keywords):
                    raise AssertionError(f"Response does not mention any of {expected_keywords}: {text!r}")
        except Exception as e:
            logger.error("Error during test with modality %(modality)s: %(e)s", dict(modality=modality, e=e))

            raise


def main():
    parser = ArgumentParser()
    parser.add_argument("--model-card-path", required=True, help="Path to .yaml file describing model parameters")
    args = parser.parse_args()
    start_test(args.model_card_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import os
        import traceback
        print("An error occurred during generation:")
        traceback.print_exc()
        os._exit(1)
