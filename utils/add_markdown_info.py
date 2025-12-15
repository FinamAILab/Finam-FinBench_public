# SPDX-License-Identifier: Apache-2.0
# Portions derived from lmarena/arena-hard-auto (Apache-2.0).
# Copyright (c) 2025 FinamAILab
# NOTE: Modified by FinamAILab on 2025-12-11: refactored API client, fixed retries, added docstrings.

import pandas as pd
import re
import os
import tiktoken
import argparse

from tqdm import tqdm
from glob import glob


def count_markdown_elements(markdown_text, suffix):
    """
    Count basic Markdown elements in a text:
    - Headers h1..h6
    - Ordered/Unordered lists
    - Bold markers (** and __)

    Returns a nested dict with keys including the given `suffix`.
    """
    counters = {
        f"header_count{suffix}": {
            "h1": len(re.findall(r"^#{1}\s", markdown_text, re.MULTILINE)),
            "h2": len(re.findall(r"^#{2}\s", markdown_text, re.MULTILINE)),
            "h3": len(re.findall(r"^#{3}\s", markdown_text, re.MULTILINE)),
            "h4": len(re.findall(r"^#{4}\s", markdown_text, re.MULTILINE)),
            "h5": len(re.findall(r"^#{5}\s", markdown_text, re.MULTILINE)),
            "h6": len(re.findall(r"^#{6}\s", markdown_text, re.MULTILINE)),
        },
        f"list_count{suffix}": {
            "ordered": len(re.findall(r"^\s*\d+\.\s", markdown_text, re.MULTILINE)),
            "unordered": len(re.findall(r"^\s*[-*+]\s", markdown_text, re.MULTILINE)),
        },
        f"bold_count{suffix}": {
            "**": len(re.findall(r"\*\*[^*\n]+\*\*", markdown_text)),
            "__": len(re.findall(r"__[^_\n]+__", markdown_text)),
        },
    }
    return counters


def remove_pattern(answer, pattern):
    """
    Remove all occurrences of the regex pattern from the answer string.
    Useful for stripping code blocks before counting markdown signals.
    """
    blocks = pattern.findall(answer)
    for block in blocks:
        answer = answer.replace(block, "")
    return answer


def get_element_counts(df, column):
    """
    Extract the last assistant's 'answer' content from a messages column
    and compute markdown element counts (excluding code blocks first).
    """
    pattern = re.compile("```([^`]*)```")
    answers = df[column].map(
        lambda messages: messages[-1]["content"]["answer"]
    )
    results = answers.map(
        lambda answer: count_markdown_elements(
            remove_pattern(answer, pattern),
            suffix="",  # Remove code block first
        )
    )

    return results.tolist()


def add_markdown_meta(row, encoder):
    """
    Build a compact 'metadata' structure containing token length
    and markdown element counts.
    """
    conv_meta = {"token_len": len(encoder.encode(row["messages"][-1]["content"]["answer"], disallowed_special=()))}
    return conv_meta | row["markdown_meta"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True, help="Input directory with *.jsonl answers")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for enriched *.jsonl")
    args = parser.parse_args()

    # Prefer a well-known encoding, fallback if the model-specific encoding is missing
    try:
        encoder = tiktoken.encoding_for_model("gpt-4o")
    except Exception:
        encoder = tiktoken.get_encoding("cl100k_base")

    print("Loading files...")
    for file in tqdm(glob(f"{args.dir}/*.jsonl")):
        data = pd.read_json(file, lines=True)

        temp = data[["uid", "messages"]].copy()
        temp["markdown_meta"] = get_element_counts(data, column="messages")

        data["metadata"] = temp.apply(lambda row: add_markdown_meta(row, encoder), axis=1)

        output_file = file.replace(args.dir, args.output_dir)
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        data.to_json(output_file, orient="records", lines=True)
