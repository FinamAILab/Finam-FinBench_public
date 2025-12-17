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
| model                        |avg_score| model                         |avg_score| model                         |avg_score|
|-----------------------------:|:-------:|------------------------------:|:-------:|------------------------------:|:-------:|
| gpt-5.2                      | 0.8820  | fin-r1-7b-think               | 0.8511  | GigaChat3-10B-A1.8B-bf16      | 0.7988  |
| T-pro-it-2.0                 | 0.8680  | minimax-m2                    | 0.8433  | fin-o1-8b-nothink             | 0.7904  |
| minimax-m1                   | 0.8658  | qwen3-8b-think                | 0.8476  | gpt-5                         | 0.7877  |
| gpt-4.1                      | 0.8632  | llama-3.3-70b                 | 0.8439  | llama-3.1-70b                 | 0.7735  |
| qwen3-235-think              | 0.8662  | glm-4.5-air                   | 0.8424  | fino1-8b-think                | 0.7485  |
| qwen3-32b-think              | 0.8618  | deepseek-chat-v3.2            | 0.8390  | fino1-8b-nothink              | 0.7461  |
| llama-4-scout                | 0.8617  | GigaChat3-702B-A36B-preview   | 0.8402  | qwen3-14b-nothink             | 0.7250  |
| qwen3-14b-think              | 0.8593  | llama-4-maverick              | 0.8369  | qwen3-32b-nothink             | 0.7345  |
| deepseek-r1-think            | 0.8591  | fin-r1-7b-nothink             | 0.8229  | qwen3-8b-nothink              | 0.6798  |
| glm-4.5                      | 0.8544	 | glm-4.6                       | 0.8067  |                               |         |
| deepseek-r1-0528-think       | 0.8562	 | qwen3-235-nothink             | 0.8110  |                               |         |
| mistral-small-3.2            | 0.8502	 | fin-o1-8b-think               | 0.8064  |                               |         |



**Table: `exams_like_rank`**
| model                      |avg_score| model                       |avg_score| model                         |avg_score|
|---------------------------:|:-------:|----------------------------:|:-------:|------------------------------:|:-------:|
| gpt-5                      | 0.8700  | minimax-m1                  | 0.7508  | llama-3.1-70b                 | 0.5402  |
| gpt-5.2                    | 0.8657  | gpt-4.1                     | 0.7050  | mistral-small-3.2             | 0.5471  |
| glm-4.5                    | 0.8272  | qwen3-235-nothink           | 0.7024  | fin-o1-8b-nothink             | 0.5330  |
| deepseek-r1-think          | 0.8265  | deepseek-chat-v3.2          | 0.7352  | fin-r1-7b-think               | 0.5133  | 
| qwen3-235-think            | 0.8292  | qwen3-14b-think             | 0.7152  | fin-o1-8b-think               | 0.5107  |
| deepseek-r1-0528-think     | 0.8147  | llama-4-scout               | 0.6852  | GigaChat3-10B-A1.8B-bf16      | 0.4697  |
| llama-4-maverick           | 0.7787  | GigaChat-2-Max              | 0.6547  | qwen3-8b-nothink              | 0.4848  |
| glm-4.5-air                | 0.7729  | llama-3.3-70b               | 0.6234  | fin-r1-7b-nothink             | 0.4316  |
| qwen3-32b-think            | 0.7712  | qwen3-8b-think              | 0.6402  | fino1-8b-think                | 0.3791  |
| T-pro-it-2.0               | 0.7665  | GigaChat3-702B-A36B-preview | 0.6322  | fino1-8b-nothink              | 0.3529  |
| glm-4.6                    | 0.7606  | qwen3-32b-nothink           | 0.5896  |                               |         |
| minimax-m2                 | 0.7595  | qwen3-14b-nothink           | 0.5466  |                               |         |


**Table: `trading_rank`**
| model                      |avg_score| model                       |avg_score| model                         |avg_score|
|---------------------------:|:-------:|----------------------------:|:-------:|------------------------------:|:-------:|
| gpt-5                      | 0.8989  | glm-4.5-air                 | 0.7477  |                               |         |
| gpt-5.2                    | 0.8849  | minimax-m2                  | 0.7324  |                               |         |
| qwen3-235-think            | 0.8144  | glm-4.6                     | 0.7094  |                               |         |
| deepseek-r1-0528-think     | 0.7993  | llama-4-maverick            | 0.7183  |                               |         |
| deepseek-r1-think          | 0.7980  | qwen3-14b-think             | 0.6924  |                               |         |
| gpt-4.1                    | 0.7753  | GigaChat3-702B-A36B-preview | 0.5708  |                               |         |
| claude-sonnet-4.5          | 0.7674  | qwen3-14b-nothink           | 0.5131  |                               |         |
| glm-4.5                    | 0.7734  | GigaChat3-10B-A1.8B-bf16    | 0.4140  |                               |         |
| qwen3-235-nothink          | 0.7709  |                             |         |                               |         |
| minimax-m1                 | 0.7478  |                             |         |                               |         |
| deepseek-chat-v3.2         | 0.7757  |                             |         |                               |         |
| claude-3.7-sonnet          | 0.7191  |                             |         |                               |         |



## License

- Code: Apache License 2.0 (see LICENSE). Includes portions from lmarena/arena-hard-auto (Apache-2.0); see NOTICE.
- Datasets (questions, prompts): CC BY-NC 4.0 (see DATASET_LICENSE). Noncommercial use only, attribution required.
- For third-party components and their licenses, see NOTICE.
