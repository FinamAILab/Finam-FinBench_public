# SPDX-License-Identifier: Apache-2.0
# Portions derived from lmarena/arena-hard-auto (Apache-2.0).
# Copyright (c) 2025 FinamAILab
# NOTE: Modified by FinamAILab on 2025-12-11: refactored API client, fixed retries, added docstrings.


import json
import yaml
import argparse
import os
import concurrent.futures
import glob

from tqdm import tqdm

from utils.completion import (
    registered_api_completion,
    load_model_answers,
    get_endpoint,
    make_config,
)

from utils.judge_utils import JUDGE_SETTINGS


def get_score(judgment, patterns):
    """
    Extract the judgment score using a list of regex patterns (0/1 boxed).
    Returns the last matched token or None.
    """
    import re
    for pattern in patterns:
        pattern = re.compile(pattern, re.IGNORECASE)
        matches = pattern.findall(judgment)
        matches = [m for m in matches if m != ""]
        if len(set(matches)) > 0:
            return matches[-1].strip("\n")
    return None


def pairwise_judgment(question, answer, configs, settings):
    """
    Construct a judge prompt from ground truth and model answer, then call judge API.
    """
    user_prompt = configs["prompt_template"].format(
        Truth=question["answer"],
        Answer=answer["messages"][-1]["content"]['answer']
    )
    messages = [{"role": "user", "content": user_prompt}]

    # Build arguments for API completions
    kwargs = settings | {
        "api_dict": get_endpoint(settings["endpoints"]),
        "messages": messages,
    }
    kwargs['temperature'] = configs['temperature']
    kwargs['max_tokens'] = configs['max_tokens']

    api_completion_func = registered_api_completion[settings["api_type"]]
    output = api_completion_func(**kwargs)

    if output is None:
        return None

    score = get_score(output['answer'], configs["regex_patterns"])

    result = {
        "score": score,
        "judgment": output,
        "prompt": messages,
    }
    return result


def judgment(args):
    """
    Compute a single judgment row and append to output_file.
    """
    answer = args['answer']

    output = {
        "uid": args['question']["uid"],
        "category": args['question']["category"],
        "judge": args['configs']['judge_model'],
        "model": answer["model"],
        "games": []
    }
    if args['question'].get('subcategory', False):
        output["subcategory"] = args['question']["subcategory"]

    result = pairwise_judgment(
        question=args['question'],
        answer=answer,
        configs=args['configs'],
        settings=args['settings'],
    )
    output["games"].append(result)

    with open(args['output_file'], "a", encoding="utf-8") as f:
        f.write(json.dumps(output, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting-file", type=str, default="config/arena-hard-v2.0.yaml", help="Benchmark config with judge and model list")
    parser.add_argument("--endpoint-file", type=str, default="config/api_config.yaml", help="Endpoint registry")
    args = parser.parse_args()
    print(args)

    configs = make_config(args.setting_file)
    endpoint_list = make_config(args.endpoint_file)

    print(f'Judge model: {configs["judge_model"]}, reference: {configs["reference"]}, temperature: {configs["temperature"]}, max tokens: {configs["max_tokens"]}')

    question_file = os.path.join("data", configs["bench_name"], "question.jsonl")
    answer_dir = os.path.join("data", configs["bench_name"], "model_answer")

    # Load all questions
    with open(question_file, encoding='utf-8') as f:
        questions = [json.loads(line) for line in f]
    num_questions = len(questions)

    # Locate model answer files by model name
    def find_model_answer_file(answer_dir, model_name):
        pattern = os.path.join(answer_dir, f"{model_name}.jsonl")
        files = glob.glob(pattern)
        if not files:
            print(f"[SKIP] Model answer file for model '{model_name}' not found in {answer_dir}. Skipping this model.")
            return None
        files.sort(key=os.path.getmtime, reverse=True)
        return files[0]

    model_list = configs["model_list"]
    model_answer_files = {model: find_model_answer_file(answer_dir, model) for model in model_list}

    # Validate file lengths and gather only valid models
    valid_models = []
    for model, answer_file in model_answer_files.items():
        if answer_file is None:
            continue
        with open(answer_file, encoding='utf-8') as f:
            answer_lines = [json.loads(line) for line in f]
        if len(answer_lines) != num_questions:
            print(f"[SKIP] Model answer file {answer_file} (model {model}) has {len(answer_lines)} answers, but there are {num_questions} questions. Skipping this model.")
            continue
        valid_models.append(model)

    # Load answers for valid models
    model_answers = {}
    for model in valid_models:
        answer_file = model_answer_files[model]
        with open(answer_file, encoding='utf-8') as f:
            answers = {}
            for line in f:
                data = json.loads(line)
                uid = data["uid"]
                answers[uid] = data
            model_answers[model] = answers

    # Output directory for judgments
    output_dir = f"data/{configs['bench_name']}/model_judgment/{configs['judge_model']}"
    output_files = {}
    for model in valid_models:
        answer_file = model_answer_files[model]
        output_basename = os.path.basename(answer_file)
        output_files[model] = os.path.join(output_dir, output_basename)
        os.makedirs(os.path.dirname(output_files[model]), exist_ok=True)

    # Load existing judgments (only for valid models)
    existing_judgments = {}
    for model in valid_models:
        output_file = output_files[model]
        if os.path.exists(output_file):
            with open(output_file, encoding='utf-8') as f:
                judgments = {}
                for line in f:
                    try:
                        data = json.loads(line)
                        uid = data["uid"]
                        judgments[uid] = data
                    except Exception:
                        continue
                existing_judgments[model] = judgments
        else:
            existing_judgments[model] = {}

    # Optional reference handling
    if configs["reference"]:
        if configs["reference"] in valid_models:
            raise ValueError("ERROR: one of the models being evaluated is used as reference.")
        ref_answer_files = {model: find_model_answer_file(answer_dir, model) for model in [configs["reference"]]}
        ref_answers = []
        for ref_model, ref_file in ref_answer_files.items():
            with open(ref_file, encoding='utf-8') as f:
                answers = {}
                for line in f:
                    data = json.loads(line)
                    uid = data["uid"]
                    answers[uid] = data
                ref_answers.append(answers)
    else:
        ref_answers = None

    endpoint_settings = endpoint_list[configs["judge_model"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=endpoint_settings["parallel"]) as executor:
        futures = []
        for model in valid_models:
            count = 0
            for question in questions:
                uid = question["uid"]

                if model in model_answers and uid not in model_answers[model]:
                    print(f"Warning: {model} answer to {question['uid']} cannot be found.")
                    continue

                if model in existing_judgments and uid in existing_judgments[model]:
                    count += 1
                    continue

                kwargs = {
                    "question": question,
                    "answer": model_answers[model][uid],
                    "reference": [ref_answer[uid] for ref_answer in ref_answers] if ref_answers else None,
                    "configs": configs,
                    "settings": endpoint_settings,
                    "output_file": output_files[model],
                }
                future = executor.submit(judgment, kwargs)
                futures.append(future)

            if count > 0:
                print(f"{count} existing judgments found (skipped).")

        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            future.result()
