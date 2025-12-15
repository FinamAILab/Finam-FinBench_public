# Finam-FinBench_public: Financial Benchmark for Evaluating LLMs

Finam-FinBench is a collection of financial benchmarks designed to evaluate LLMs across financial literacy, numerical reasoning, document/table understanding, and decision-making tasks. It supports both API-based models (OpenAI-compatible) and local engines (e.g., vLLM, sglang).

## Contents

- [Installation](#Installation)
- [Scoring: API, local server, and sglang](#Scoring-(API,-local-server,-sglang))
- [Generating answers and evaluating with a judge](#Generating-Answers-and-Judge-Evaluations)
- [Aggregating and viewing results](#Aggregating-and-Viewing-Results)
- [Result structure](#Result-structure)
- [Benchmarks overview](#Benchmarks-overview)
- [Contributing](#Contributing)
- [Ranking result](#Ranking-result)

---

## Installation

1. Clone the repository:

    ```bash
    git clone https://github.com/FinamAILab/Finam-FinBench_public.git
    cd Finam-FinBench_public
    ```

2. Create a virtual environment and install dependencies:

    ```bash
    python3.11 -m venv env
    source env/bin/activate
    pip install -r requirements.txt
    ```

---

## Scoring (API, local server, sglang)

### Using API or an OpenAI-compatible local server

- **Ensure the model is configured in config/api_config.yaml (see inline comments).**
    - Example (local vLLM with OpenAI-compatible API):
        ```yaml
        my-model:
            endpoints:
                - api_base: http://localhost:8000/v1
                  api_key: sk-localtest
            api_type: openai
            model: TheFinAI/Fin-o1-8B
            temperature: 0.6
            max_tokens: 2500
            ...
        ```

- **Running a model from HuggingFace via vLLM**
    - Launch a local server:
        ```bash
        python -m vllm.entrypoints.openai.api_server \
          --model SUFE-AIFLM-Lab/Fin-R1 \
          --port 8000 \
          --gpu-memory-utilization 0.9 \
          --max-model-len 16384
        ```
    - Verify port and base URL match your `config/api_config.yaml`.

- **sglang engine (optional)**
    For large local batch completion via sglang, see utils/sglang_server.py and the sglang engine in utils/completion.py. An example engine entry can be configured similarly to others, but with local_engine: true and api_type: sglang.

---

## Generating Answers and Judge Evaluations

1. **Add your model to the selected benchmark config (e.g., config/cfa_like_level_1.yaml):**

    ```yaml
    model_list:
      - my-model
    ```

2. **Generate answers:**

    ```bash
    python gen_answer.py --config-file config/cfa_like_level_1.yaml
    ```

3. **Evaluate with a judge model:**

    ```bash
    python gen_judgment.py --setting-file config/cfa_like_level_1.yaml
    ```

---

## Aggregating and Viewing Results

- Aggregate results across judges and models:

    ```bash
    python show_result.py
    ```

- This produces per-bench CSV files and a wide CSV at:
data/all_benchmarks_results.csv

---

## Result Structure

- All judgments are stored under: `data/<bench_name>/model_judgment/<judge_model>/...`
- Wide CSV: `data/all_benchmarks_results.csv`

**If a model wasn’t run on some bench, the joined cell will be NaN in the wide CSV.**

---

## Benchmarks Overview

### FinQA (1,147 questions)

A benchmark for evaluating LLMs on financial tasks: questions about financial situations and reports that require textual, arithmetic, and logical reasoning.

- Financial literacy
- Text understanding and information extraction
- Mathematical skills
- Multi-step reasoning
- Step-by-step explanation generation

---

### ConvFinQA (421 dialogues, 1,488 questions)

A conversational extension of FinQA: tasks for conversational financial numerical reasoning.

- Financial literacy
- Reading and analyzing documents/tables
- Multi-step calculations
- Managing conversational context

---

### TATQA (1,668 questions)

Evaluation on tasks requiring integration of information from tables and text, particularly in finance and business domains.

- Information extraction from tables and text
- Multi-step numerical reasoning
- Understanding terminology
- Explaining the answer

---

### CFA_like_level_1 (1,069) / CFA_like_level_2 (293) / CFA_like_level_3 (318)

| Level   | Focus                                              | Format         | Skills                                 | Depth     | Recommended Experience     | Pass rate |
|---------|-----------------------------------------------------|----------------|-----------------------------------------|-----------|----------------------------|-----------|
| Level 1 | Theory and fundamentals, investments, ethics        | Q&A            | Recall, basic calculations               | Foundational | Beginner, 0–1 year         | ~60–65%   |
| Level 2 | Analysis, interpretation, multi-step computations   | Case + questions | Analysis, synthesis                    | Advanced  | 1–3 years in finance       | ~60–65%   |
| Level 3 | Portfolio, knowledge integration, decision-making   | Item set       | Decision-making, integration             | Expert    | 3+ years in investing      | ~60–65%   |

---

### CMT_like_level_2 (251 questions)

| Level        | Focus                          | Format        | Skills                                     | Depth     | Recommended Experience | Pass rate |
|--------------|--------------------------------|---------------|--------------------------------------------|-----------|------------------------|-----------|
| CMT Level 2  | Technical analysis, trade decisions | Case analysis | Indicators, interpretation, risk management | Advanced  | 1–3 years of experience | ~50–60%  |

---

### VLigaBench-ru (324 questions)

- olympiad_VL_economics — 55 tasks (final stage)
- olympiad_VL_pre_economics — 78 questions (qualifying stage)
- olympiad_VL_finance_and_investment — 111 tasks (final stage)
- olympiad_VL_pre_finance_and_investment — 80 questions (qualifying stage)

**Skills:**
- Economic theory (micro-/macroeconomics, models, markets)
- Financial analysis (statements, multiples, valuation)
- Investment strategies (portfolio analysis, decision-making)
- Mathematical skills (calculations, formulas)
- Logical reasoning (argumentation, comparisons)
- Interpreting complex data
- Real-world case analysis

---

### Trading_TA  (413 questions)

A benchmark on professional technical analysis and trading patterns.
Rule- and calculation-oriented format, closer to practical CMT Level III tasks.

**Skills:**
- Pattern recognition
- Seasonality
- Momentum
- Entry rules and system optimization

---

### Trading_derivatives  (544 questions)

A set of applied training problems on derivatives, options pricing, and market microstructure.
Formula-driven answers tightly linked to market logic; suitable for financial-mathematical models.

**Skills:**
- Options knowledge and pricing
- Returns and duration
- Synthetic strategies
- Arbitrage

---

## Ranking result

**Table: `domain_rank_public_benchs`**
| model                        | rank | model                         | rank | model                         | rank |
|-----------------------------:|:----:|------------------------------:|:----:|------------------------------:|:----:|
| gpt-5.2                      | 1.0  | fin-r1-7b-think               | 13.0 | GigaChat3-10B-A1.8B-bf16      | 25.0 |
| T-pro-it-2.0                 | 2.0  | minimax-m2                    | 14.0 | fin-o1-8b-nothink             | 25.0 |
| minimax-m1                   | 3.0  | qwen3-8b-think                | 15.0 | gpt-5                         | 27.0 |
| gpt-4.1                      | 4.0  | llama-3.3-70b                 | 16.0 | llama-3.1-70b                 | 28.0 |
| qwen3-235-think              | 4.0  | glm-4.5-air                   | 17.0 | fino1-8b-think                | 29.0 |
| qwen3-32b-think              | 6.0  | deepseek-chat-v3.2            | 18.0 | fino1-8b-nothink              | 30.0 |
| llama-4-scout                | 7.0  | GigaChat3-702B-A36B-preview   | 19.0 | qwen3-14b-nothink             | 31.0 |
| qwen3-14b-think              | 8.0  | llama-4-maverick              | 19.0 | qwen3-32b-nothink             | 32.0 |
| deepseek-r1-think            | 9.0  | fin-r1-7b-nothink             | 21.0 | qwen3-8b-nothink              | 33.0 |
| glm-4.5                      | 10.0 | glm-4.6                       | 22.0 |                               |      |
| deepseek-r1-0528-think       | 11.0 | qwen3-235-nothink             | 22.0 |                               |      |
| mistral-small-3.2            | 12.0 | fin-o1-8b-think               | 24.0 |                               |      |



**Table: `exams_like_rank`**
| model                      | rank | model                       | rank | model                         | rank |
|---------------------------:|:----:|----------------------------:|:----:|------------------------------:|:----:|
| gpt-5                      | 1.0  | minimax-m1                  | 13.0 | llama-3.1-70b                 | 25.0 |
| gpt-5.2                    | 2.0  | gpt-4.1                     | 14.0 | mistral-small-3.2             | 26.0 |
| glm-4.5                    | 3.0  | qwen3-235-nothink           | 15.0 | fin-o1-8b-nothink             | 27.0 |
| deepseek-r1-think          | 4.0  | deepseek-chat-v3.2          | 16.0 | fin-r1-7b-think               | 28.0 |
| qwen3-235-think            | 4.0  | qwen3-14b-think             | 17.0 | fin-o1-8b-think               | 29.0 |
| deepseek-r1-0528-think     | 6.0  | llama-4-scout               | 18.0 | GigaChat3-10B-A1.8B-bf16      | 30.0 |
| llama-4-maverick           | 7.0  | GigaChat-2-Max              | 19.0 | qwen3-8b-nothink              | 30.0 |
| glm-4.5-air                | 8.0  | llama-3.3-70b               | 20.0 | fin-r1-7b-nothink             | 32.0 |
| qwen3-32b-think            | 9.0  | qwen3-8b-think              | 21.0 | fino1-8b-think                | 33.0 |
| T-pro-it-2.0               | 10.0 | GigaChat3-702B-A36B-preview | 22.0 | fino1-8b-nothink              | 34.0 |
| glm-4.6                    | 10.0 | qwen3-32b-nothink           | 23.0 |                               |      |
| minimax-m2                 | 12.0 | qwen3-14b-nothink           | 24.0 |                               |      |


**Table: `trading_rank`**
| model                      | rank | model                       | rank | model                         | rank |
|---------------------------:|:----:|----------------------------:|:----:|------------------------------:|:----:|
| gpt-5                      | 1.0  | glm-4.5-air                 | 12.0 |                               |      |
| gpt-5.2                    | 2.0  | minimax-m2                  | 12.0 |                               |      |
| qwen3-235-think            | 3.0  | glm-4.6                     | 15.0 |                               |      |
| deepseek-r1-0528-think     | 4.0  | llama-4-maverick            | 16.0 |                               |      |
| deepseek-r1-think          | 4.0  | qwen3-14b-think             | 17.0 |                               |      |
| gpt-4.1                    | 6.0  | GigaChat3-702B-A36B-preview | 18.0 |                               |      |
| claude-sonnet-4.5          | 7.0  | qwen3-14b-nothink           | 19.0 |                               |      |
| glm-4.5                    | 8.0  | GigaChat3-10B-A1.8B-bf16    | 20.0 |                               |      |
| qwen3-235-nothink          | 8.0  |                             |      |                               |      |
| minimax-m1                 | 10.0 |                             |      |                               |      |
| deepseek-chat-v3.2         | 11.0 |                             |      |                               |      |
| claude-3.7-sonnet          | 12.0 |                             |      |                               |      |



## License

- Code: Apache License 2.0 (see LICENSE). Includes portions from lmarena/arena-hard-auto (Apache-2.0); see NOTICE.
- Datasets (questions, prompts): CC BY-NC 4.0 (see DATASET_LICENSE). Noncommercial use only, attribution required.
- For third-party components and their licenses, see NOTICE.
