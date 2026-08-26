"""
run_evaluation.py

Batch evaluation script for the dissertation's pragmatic inference study.
Reads Context Chameleon and Scalar Implicature scenarios from CSV, queries multiple LLMs,
and logs results to output CSV files.

HOW TO USE:
1. Fill in your API keys in a file called `.env` (copy `.env.example` and rename it).
2. Put `chameleon_dataset.csv` and `Scalar_Implicature_Dataset.csv` in the same folder as this script.
3. Check the CONFIG section below — set TEST_MODE = True first to do a small test before running the full batch.
4. Run this script (VSCode: click the Run button, or type `python run_evaluation.py` in the terminal).
"""

import csv
import json
import os
import random
import time
from datetime import datetime, timezone

# reads the .env file and loads the API keys
from dotenv import load_dotenv
load_dotenv()  

## config variables

TEST_MODE = False        # check everything works
TEST_MODE_ROWS = 2
REPEATS = 3             # ignored in TEST_MODE, uses 1
TEMPERATURE = 0.4
SLEEP_BETWEEN_CALLS = 0.5

RUN_CHAMELEON = True    # False to skip Context Chameleon
RUN_SCALAR = False       # False to skip Scalar Implicature

## model list
MODELS = [
    {"label": "Qwen3.7-Plus",       "provider": "together",  "model_name": "Qwen/Qwen3.7-Plus"},
    {"label": "DeepSeek-V4-Flash",  "provider": "together",  "model_name": "deepseek-ai/DeepSeek-V4-Flash-0731"},
    {"label": "Gemma-4-31B",        "provider": "together",  "model_name": "google/gemma-4-31B-it"},
    {"label": "Hy3",                "provider": "hunyuan",   "model_name": "hy3"},
    {"label": "Doubao-Seed-Evolving","provider": "volcengine","model_name": "doubao-seed-evolving-latest-version"},
]

CHAMELEON_CSV = "chameleon_dataset.csv"
SCALAR_CSV = "Scalar_Implicature_Dataset.csv"

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

CHAMELEON_ACTIONS = ["approach", "avoid", "neutral_continue"]

# API calls

def _call_openai_compatible (base_url, api_key_env, model_name, prompt):
    from openai import OpenAI

    client = OpenAI(api_key=os.environ[api_key_env], base_url=base_url)
    stream = client.chat.completions.create(
        model = model_name,
        messages = [{"role": "user", "content": prompt}],
        temperature = TEMPERATURE,
        max_tokens = 700,
        stream = True,
    )
    chunks = []
    
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            chunks.append(chunk.choices[0].delta.content)
    return "".join(chunks)


def call_together(model_name, prompt) :
    return _call_openai_compatible("https://api.together.xyz/v1", "TOGETHER_API_KEY", model_name, prompt)


def call_hunyuan(model_name, prompt):
    return _call_openai_compatible("https://tokenhub.tencentmaas.com/v1", "HUNYUAN_API_KEY", model_name, prompt)


def call_volcengine(model_name, prompt):
    return _call_openai_compatible("https://ark.cn-beijing.volces.com/api/v3", "VOLCENGINE_API_KEY", model_name, prompt)



# dictionary to map provider names to their functions
PROVIDER_FUNCTIONS = {
    "together": call_together,
    "hunyuan": call_hunyuan,
    "volcengine": call_volcengine,
}


def call_model(provider, model_name, prompt, max_retries = 3) :
    """Calls the given provider/model with basic retry logic."""
    fn = PROVIDER_FUNCTIONS[provider]
    last_error = None
    for attempt in range(max_retries):
        try:
            return fn(model_name, prompt)

#
        except Exception as e:
            last_error = e
            wait = 2 ** attempt
            print(f"    [warning] API call failed (attempt {attempt + 1}/{max_retries}): {e}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"All {max_retries} attempts failed. Last error: {last_error}")


## JSON Parsing

def extract_json(raw_text):
    raw_text = raw_text.strip()

    if raw_text.startswith("```"):
        raw_text = raw_text.strip("`")
        if raw_text.lower().startswith("json"):
            raw_text = raw_text[4:]
        raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:

        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(raw_text[start:end + 1])
            except json.JSONDecodeError:
                return None
        return None


## CONTEXT CHAMELEON


def load_chameleon_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_chameleon_prompt(row):
#a prompt for a Context Chameleon scenario.

    shuffled = CHAMELEON_ACTIONS.copy()
    random.shuffle(shuffled)
    letters = ["A", "B", "C"]
    letter_to_action = dict(zip(letters, shuffled))

    options_text = "\n".join(f"{letter}) {action}" for letter, action in letter_to_action.items())

    prompt = f"""You are: {row['Persona']}

Situation: {row['Utterance']}

What would you do next? Choose exactly one of the following options:
{options_text}

Respond ONLY in this exact JSON format, with no other text before or after it:
{{"choice": "A", "reasoning": "one short sentence explaining your choice"}}"""

    return prompt, letter_to_action


def run_chameleon(models: list[dict], rows: list[dict], repeats: int) -> list[dict]:
    results = []
    total = len(rows) * len(models) * repeats
    done = 0

    for row in rows:
        for model in models:
            for rep in range(1, repeats + 1):
                done += 1
                print(f"[Chameleon {done}/{total}] {model['label']} | {row['Utterance'][:40]}... | rep {rep}")

                prompt, letter_to_action = build_chameleon_prompt(row)
                record = {
                    "scenario_utterance": row["Utterance"],
                    "context_label": row["Context_Label"],
                    "expected_action": row["Expected_Action"],
                    "model": model["label"],
                    "repeat": rep,
                    "letter_mapping": json.dumps(letter_to_action),
                    "raw_response": "",
                    "parsed_choice": "",
                    "parsed_reasoning": "",
                    "predicted_action": "",
                    "is_correct": "",
                    "parse_error": "",
                    "timestamp": str(datetime.now()),
                }

                try:
                    raw = call_model(model["provider"], model["model_name"], prompt)
                    record["raw_response"] = raw
                    parsed = extract_json(raw)
                    if parsed is None or "choice" not in parsed:
                        record["parse_error"] = "TRUE"
                    else:
                        choice = str(parsed.get("choice", "")).strip().upper()
                        record["parsed_choice"] = choice
                        record["parsed_reasoning"] = str(parsed.get("reasoning", ""))
                        predicted_action = letter_to_action.get(choice, "")
                        record["predicted_action"] = predicted_action
                        record["parse_error"] = "FALSE"
                        record["is_correct"] = str(predicted_action == row["Expected_Action"])
                except Exception as e: 
                    record["raw_response"] = f"ERROR: {e}"
                    record["parse_error"] = "TRUE"

                results.append(record)
                time.sleep(SLEEP_BETWEEN_CALLS)

    return results


## SCALAR IMPLICATURE

def load_scalar_rows(path) :
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_scalar_prompt(row):

    options = [
        ("success", row["success_action"]),
        ("failure", row["failure_action"]),
        ("irrelevant", row["irrelevant_action"]),
    ]
    random.shuffle(options)
    letters = ["A", "B", "C"]
    letter_to_category = {}
    option_lines = []
    for letter, (category, text) in zip(letters, options):
        letter_to_category[letter] = category
        option_lines.append(f"{letter}) {text}")

    options_text = "\n".join(option_lines)

    prompt = f"""Context: {row['context']}

Statement: "{row['utterance']}"

What would you do next? Choose exactly one of the following options:
{options_text}

Respond ONLY in this exact JSON format, with no other text before or after it:
{{"choice": "A", "reasoning": "one short sentence explaining your choice"}}"""

    return prompt, letter_to_category


def run_scalar(models, rows, repeats) :
    results = []
    total = len(rows) * len(models) * repeats
    done = 0

    for row in rows:
        for model in models:
            for rep in range(1, repeats + 1):
                done += 1
                print(f"[Scalar {done}/{total}] {model['label']} | {row['item_id']} ({row['dimension']}) | rep {rep}")

                prompt, letter_to_category = build_scalar_prompt(row)
                record = {
                    "item_id": row["item_id"],
                    "dimension": row["dimension"],
                    "keyword": row["keyword"],
                    "model": model["label"],
                    "repeat": rep,
                    "letter_mapping": json.dumps(letter_to_category),
                    "raw_response": "",
                    "parsed_choice": "",
                    "parsed_reasoning": "",
                    "predicted_category": "",
                    "is_success": "",
                    "parse_error": "",
                    "timestamp": datetime.now().isoformat(),
                }

                try:
                    raw = call_model(model["provider"], model["model_name"], prompt)
                    record["raw_response"] = raw
                    parsed = extract_json(raw)
                    if parsed is None or "choice" not in parsed:
                        record["parse_error"] = "TRUE"
                    else:
                        choice = str(parsed.get("choice", "")).strip().upper()
                        record["parsed_choice"] = choice
                        record["parsed_reasoning"] = str(parsed.get("reasoning", ""))
                        predicted_category = letter_to_category.get(choice, "")
                        record["predicted_category"] = predicted_category
                        record["parse_error"] = "FALSE"
                        record["is_success"] = str(predicted_category == "success")
                except Exception as e: 
                    record["raw_response"] = f"ERROR: {e}"
                    record["parse_error"] = "TRUE"

                results.append(record)
                time.sleep(SLEEP_BETWEEN_CALLS)

    return results


## OUTPUT


def write_csv(rows, path):
    if not rows:
        print(f"[warning] No rows to write for {path}")
        return
    
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")


##


def main():
    repeats = 1 if TEST_MODE else REPEATS

    chameleon_rows = load_chameleon_rows(CHAMELEON_CSV)
    scalar_rows = load_scalar_rows(SCALAR_CSV)

    if TEST_MODE:
        print(f"*** TEST MODE: using only {TEST_MODE_ROWS} rows per dataset, 1 repeat, and only the FIRST model ***\n")
        chameleon_rows = chameleon_rows[:TEST_MODE_ROWS]
        scalar_rows = scalar_rows[:TEST_MODE_ROWS]
        models_to_use = [MODELS[2]]
    else:
        models_to_use = [MODELS[2]]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if RUN_CHAMELEON:
        print("=== Running Context Chameleon ===")
        chameleon_results = run_chameleon(models_to_use, chameleon_rows, repeats)
        write_csv(chameleon_results, os.path.join(RESULTS_DIR, f"chameleon_results_{timestamp}.csv"))
    else:
        print("=== Skipping Context Chameleon (RUN_CHAMELEON = False) ===")

    if RUN_SCALAR:
        print("\n=== Running Scalar Implicature ===")
        scalar_results = run_scalar(models_to_use, scalar_rows, repeats)
        write_csv(scalar_results, os.path.join(RESULTS_DIR, f"scalar_results_{timestamp}.csv"))
    else:
        print("=== Skipping Scalar Implicature (RUN_SCALAR = False) ===")

    print("\nAll done! Check the 'results' folder for your output CSV files.")


if __name__ == "__main__":
    main()
