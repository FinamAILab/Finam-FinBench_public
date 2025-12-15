# SPDX-License-Identifier: Apache-2.0
# Portions derived from lmarena/arena-hard-auto (Apache-2.0).
# Copyright (c) 2025 FinamAILab
# NOTE: Modified by FinamAILab on 2025-12-11: refactored API client, fixed retries, added docstrings.


import argparse
import json
import os
import re
import time
import concurrent.futures

import tiktoken
import shortuuid
import tqdm

from utils.add_markdown_info import count_markdown_elements, remove_pattern
from utils.completion import (
    load_questions,
    load_model_answers,
    make_config,
    get_endpoint,
    registered_api_completion,
    registered_engine_completion,
    reorg_answer_file,
    API_ERROR_OUTPUT,
)


def load_existing_uids(answer_file):
    """
    Read an existing model answer file and collect all UIDs already answered.
    This prevents duplicated entries if the run is resumed.
    """
    uids = set()
    if os.path.exists(answer_file):
        with open(answer_file, 'r', encoding='utf-8') as fin:
            for line in fin:
                try:
                    entry = json.loads(line)
                    if 'uid' in entry:
                        uids.add(entry['uid'])
                except Exception:
                    continue
    return uids


def apply_thinking_mode(prompt, prompt_prefix=None, prompt_suffix=None):
    """
    Apply optional prefix/suffix for "thinking" mode. If provided in settings,
    they will be applied as-is (priority: explicit prefix/suffix from settings).
    """
    if prompt_prefix:
        prompt = prompt_prefix + prompt
    if prompt_suffix:
        prompt = prompt.rstrip() + prompt_suffix
    return prompt


def get_answer(question: dict, answer_file: str, settings: dict):
    """
    Query a single model for a single question and append the result to answer_file (jsonl).
    """
    messages = []
    if "sys_prompt" in settings:
        messages.append({"role": "system", "content": settings["sys_prompt"]})

    prompt = question["prompt"]
    prompt_prefix = settings.get("prompt_prefix", None)
    prompt_suffix = settings.get("prompt_suffix", None)
    prompt = apply_thinking_mode(prompt, prompt_prefix, prompt_suffix)

    model_name = settings["model"]
    messages.append({"role": "user", "content": prompt})

    # Retrieve the API completion function from registry
    api_completion_func = registered_api_completion[settings["api_type"]]

    # Build arguments for API completion
    kwargs = settings | {
        "api_dict": get_endpoint(settings["endpoints"]),
        "messages": messages,
    }
    output = api_completion_func(**kwargs)
    if output is API_ERROR_OUTPUT:
        return

    # Append the raw structured output dict to messages for judging later
    messages.append({"role": "assistant", "content": output})

    # Dump answers row
    ans = {
        "uid": question["uid"],
        "ans_id": shortuuid.uuid(),
        "model": model_name,
        "messages": messages,
        "tstamp": time.time(),
    }

    # Compute metadata
    encoding = tiktoken.encoding_for_model("gpt-4o")
    metadata = {
        "token_len": len(encoding.encode(output['answer'], disallowed_special=()))
    }
    ans["metadata"] = metadata | count_markdown_elements(
        remove_pattern(
            output['answer'],
            re.compile("```([^`]*)```")
        ),
        suffix="",
    )

    os.makedirs(os.path.dirname(answer_file), exist_ok=True)
    with open(answer_file, "a", encoding="utf-8") as fout:
        fout.write(json.dumps(ans, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config-file", type=str, default="config/gen_answer_config.yaml",
        help="Benchmark config file (selects bench and model list)"
    )
    parser.add_argument(
        "--endpoint-file", type=str, default="config/api_config.yaml",
        help="Endpoint/model settings registry"
    )
    args = parser.parse_args()

    config = make_config(args.config_file)
    endpoints = make_config(args.endpoint_file)

    existing_answer = load_model_answers(os.path.join("data", config["bench_name"], "model_answer"))

    print(config)

    for model in config["model_list"]:
        assert model in endpoints, f"Model '{model}' is not found in endpoint registry."
        endpoint_settings = endpoints[model]

        question_file = os.path.join("data", config["bench_name"], "question.jsonl")
        questions = load_questions(question_file)

        answer_file = os.path.join("data", config["bench_name"], "model_answer", f"{model}.jsonl")
        print(f"Output to {answer_file}")

        existing_uids = load_existing_uids(answer_file)
        questions_to_answer = [q for q in questions if q["uid"] not in existing_uids]
        if len(existing_uids) > 0:
            print(f"Found {len(existing_uids)} existing answers in {answer_file}")

        if not questions_to_answer:
            print("All questions already answered for this model!")
            continue

        parallel = endpoint_settings.get("parallel", 1)

        # Local engines (e.g., sglang batch) vs remote API
        if endpoint_settings.get('local_engine', False):
            local_completion_func = registered_engine_completion[endpoint_settings['api_type']]

            kwargs = endpoint_settings | {
                "answer_file": answer_file,
                "batch_context": questions_to_answer,
            }
            local_completion_func(**kwargs)

            reorg_answer_file(answer_file)

        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as executor:
                futures = []
                for index, question in enumerate(questions_to_answer):
                    future = executor.submit(
                        get_answer,
                        question,
                        answer_file,
                        endpoint_settings,
                    )
                    futures.append(future)
                for future in tqdm.tqdm(
                    concurrent.futures.as_completed(futures), total=len(futures)
                ):
                    future.result()

            reorg_answer_file(answer_file)
