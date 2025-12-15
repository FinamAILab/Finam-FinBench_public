# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FinamAILab


import os
import json
import pandas as pd
from pathlib import Path
import re

def read_jsonl(filename):
    """
    Read a JSONL file into a list of dicts.
    """
    data = []
    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def extract_score(judgment_obj):
    """
    Extracts numeric score (0/1) from a judgment object.
    It first tries 'games[0].score'. If not present, it matches common 'boxed' patterns.
    """
    score = judgment_obj.get('games', [{}])[0].get('score')
    if score is not None:
        try:
            return int(score)
        except Exception:
            pass

    answer_str = judgment_obj.get('games', [{}])[0].get('judgment', {}).get('answer', '')

    # A broader set of patterns similar to config regex_patterns
    patterns = [
        r'\\boxed\{([01])\}',
        r'boxed\$\$\{\s*([01])\s*\}\$\$',
        r'boxed\$\$\s*([01])\s*\$\$',
        r'boxed\{\s*([01])\s*\}',
        r'boxed\{\{\s*([01])\s*\}\}',
        r'\*\*\s*boxed\$\$\{\s*([01])\s*\}\$\$\s*\*\*',
        r'\*\*boxed\$\$\{\s*([01])\s*\}\$\$\*\*',
        r'\#\#\#\s*boxed\$\$\{\s*([01])\s*\}\$\$\s*\#\#\#',
        r'boxed$$\{([01])\}$$',
    ]
    for p in patterns:
        m = re.findall(p, answer_str, flags=re.IGNORECASE)
        if m:
            try:
                return int(m[-1])
            except Exception:
                continue

    return 0

def aggregate_bench(bench_path, bench_name):
    """
    Returns a DataFrame with judge, model, and mean score per bench for all models.
    """
    judgment_dir = Path(bench_path) / "model_judgment"
    if not judgment_dir.exists():
        return pd.DataFrame()
    all_results = []
    for judge_dir in judgment_dir.iterdir():
        if not judge_dir.is_dir():
            continue
        judge_name = judge_dir.name
        for result_file in judge_dir.glob("*.jsonl"):
            model_results = read_jsonl(result_file)
            if not model_results:
                continue
            model_name = model_results[0].get('model')
            scores = [extract_score(j) for j in model_results]
            mean_score = sum(scores) / len(scores) if scores else None
            all_results.append({
                "judge": judge_name,
                "model": model_name,
                bench_name: mean_score
            })
    return pd.DataFrame(all_results)

def main():
    """
    Aggregate all bench judgments into per-bench CSV and a global wide CSV.
    """
    base_data_path = Path('./data')
    print(base_data_path)
    benches = [d.name for d in base_data_path.iterdir() if d.is_dir() and not d.name.startswith('.')]
    all_results = []

    for bench in benches:
        bench_path = base_data_path / bench
        df = aggregate_bench(bench_path, bench)
        if not df.empty:
            bench_csv = bench_path / f"{bench}_results.csv"
            df.to_csv(bench_csv, index=False)
            print(f"Saved results for {bench} to {bench_csv}")
            all_results.append(df)

    if all_results:
        from functools import reduce
        wide_df = reduce(lambda left, right: pd.merge(left, right, on=["judge", "model"], how="outer"), all_results)
        wide_csv = base_data_path / "all_benchmarks_results.csv"
        wide_df.to_csv(wide_csv, index=False)
        print(f"Saved global wide-CSV to {wide_csv}")

if __name__ == "__main__":
    main()
