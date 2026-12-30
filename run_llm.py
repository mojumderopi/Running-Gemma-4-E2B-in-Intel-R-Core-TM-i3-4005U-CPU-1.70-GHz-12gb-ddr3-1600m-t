#!/usr/bin/env python3
"""Run the assignment's four tasks using a local Ollama model."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import ollama

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
SYSTEM_PATH = ROOT / "system" / "default.txt"
OUTPUT_PATH = ROOT / "outputs" / "results.csv"

CSV_FIELDS = [
    "task",
    "temperature",
    "run_number",
    "response_time_seconds",
    "word_count",
    "response",
]


class AssignmentError(Exception):
    """Expected setup, file, or Ollama error."""


def read_text(path: Path) -> str:
    if not path.is_file():
        raise AssignmentError(f"Required file is missing: {path.relative_to(ROOT)}")
    return path.read_text(encoding="utf-8").strip()


def load_config() -> dict:
    if not CONFIG_PATH.is_file():
        raise AssignmentError("Required file is missing: config.json")
    try:
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssignmentError(f"config.json is not valid JSON: {exc}") from exc

    required = {
        "model", "temperatures", "runs_per_setting",
        "default_temperature", "max_tokens"
    }
    missing = required - config.keys()
    if missing:
        raise AssignmentError(
            "config.json is missing setting(s): " + ", ".join(sorted(missing))
        )
    if not isinstance(config["temperatures"], list) or not config["temperatures"]:
        raise AssignmentError("config.json: temperatures must be a non-empty list.")
    if not isinstance(config["runs_per_setting"], int) or config["runs_per_setting"] < 1:
        raise AssignmentError("config.json: runs_per_setting must be a positive integer.")
    return config


def prepare_tasks():
    # All prompts and input texts are read from the assignment's standard files.
    tasks = [
        ("capabilities", "prompts/capabilities.txt", None, False),
        ("summarization", "prompts/summarize.txt", "inputs/passage.txt", True),
        ("sentiment", "prompts/sentiment.txt", "inputs/review.txt", False),
        ("email", "prompts/email.txt", None, False),
    ]

    prepared = []
    for task_name, prompt_rel, input_rel, is_summary in tasks:
        prompt = read_text(ROOT / prompt_rel)
        if input_rel:
            input_text = read_text(ROOT / input_rel)
            if "{input}" not in prompt:
                raise AssignmentError(
                    f"{prompt_rel} must contain the {{input}} placeholder."
                )
            prompt = prompt.replace("{input}", input_text)
        elif "{input}" in prompt:
            raise AssignmentError(
                f"{prompt_rel} contains {{input}} but no input file was configured."
            )
        prepared.append((task_name, prompt, is_summary))
    return prepared


def check_only():
    config = load_config()
    system_text = read_text(SYSTEM_PATH)
    tasks = prepare_tasks()
    (ROOT / "outputs").mkdir(exist_ok=True)
    # Create the CSV with its header if it does not already exist.
    if not OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as csv_file:
            csv.DictWriter(csv_file, fieldnames=CSV_FIELDS).writeheader()
    print("Preflight check passed. No model was called.")
    print(f"Model configured: {config['model']}")
    print(f"System instructions: loaded ({len(system_text)} characters)")
    print(f"Tasks prepared: {', '.join(task[0] for task in tasks)}")
    print(f"CSV path: {OUTPUT_PATH.relative_to(ROOT)}")
    print("Next step: run `python run_llm.py` when ready to use Ollama.")


def ask_ollama(model: str, system_text: str, prompt: str,
               temperature: float, max_tokens: int) -> tuple[str, float]:
    start = time.perf_counter()
    try:
        result = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_text},
                {"role": "user", "content": prompt},
            ],
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        )
    except Exception as exc:
        message = str(exc)
        if "connect" in message.lower() or "refused" in message.lower():
            raise AssignmentError(
                "Could not connect to Ollama. Start Ollama and check it with "
                "`ollama list`, then try again."
            ) from exc
        raise AssignmentError(f"Ollama request failed: {message}") from exc

    elapsed = time.perf_counter() - start
    return result["message"]["content"].strip(), elapsed


def run_all():
    config = load_config()
    system_text = read_text(SYSTEM_PATH)
    tasks = prepare_tasks()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Each run creates a fresh results file for this run of the assignment.
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for task_name, prompt, is_summary in tasks:
            temperatures = (
                config["temperatures"] if is_summary
                else [config["default_temperature"]]
            )
            repetitions = config["runs_per_setting"] if is_summary else 1

            for temperature in temperatures:
                for run_number in range(1, repetitions + 1):
                    print(
                        f"\n=== {task_name} | temperature={temperature} "
                        f"| run={run_number} ===",
                        flush=True,
                    )
                    response, elapsed = ask_ollama(
                        config["model"], system_text, prompt,
                        temperature, config["max_tokens"]
                    )
                    word_count = len(response.split())
                    print(response, flush=True)
                    writer.writerow({
                        "task": task_name,
                        "temperature": temperature,
                        "run_number": run_number,
                        "response_time_seconds": round(elapsed, 3),
                        "word_count": word_count,
                        "response": response,
                    })
                    csv_file.flush()

    print(f"\nFinished. Results saved to: {OUTPUT_PATH.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate files/config and prepare CSV without calling the model",
    )
    args = parser.parse_args()

    try:
        if args.check_only:
            check_only()
        else:
            run_all()
    except AssignmentError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except OSError as exc:
        print(f"ERROR: Could not read/write a project file: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
