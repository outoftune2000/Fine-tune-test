import os
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from unsloth import FastLanguageModel

import torch

TRAIN_DATASET = os.getenv("TRAIN_DATASET", "dataset.jsonl")
dataset_path = Path(TRAIN_DATASET)
if not dataset_path.is_absolute():
    dataset_path = Path(__file__).parent / TRAIN_DATASET

stem = dataset_path.stem
OUTPUT_BASE = os.getenv("OUTPUT_BASE_DIR", "/games/finetuned_model")
ADAPTER = f"{OUTPUT_BASE}/router_{stem}"

COMPARE_DATASET = os.getenv("COMPARE_DATASET", "")
if COMPARE_DATASET:
    compare_path = Path(COMPARE_DATASET)
    if not compare_path.is_absolute():
        compare_path = Path(__file__).parent / COMPARE_DATASET
    COMPARE_ADAPTER = f"{OUTPUT_BASE}/router_{compare_path.stem}"
else:
    COMPARE_ADAPTER = ""

PROMPT_TMPL = """System: You are an intent router. Decide whether the user prompt requires a live web search for up-to-date information. Output exactly 0 for No Search, or 1 for Search. Do not output anything else.

User: {user}
Output: """

SANITY_CASES = [
    ("0", "what's 8 times 47"),
    ("0", "python list comprehension example"),
    ("0", "how do hash maps work"),
    ("0", "RAM vs ROM explain"),
    ("0", "convert 50 celsius to fahrenheit"),
    ("0", "regex matching urls"),
    ("0", "what does ACID stand for in databases"),
    ("0", "fibonacci function in javascript"),
    ("0", "how to print to console in rust"),
    ("0", "formula for compound interest"),
    ("0", "translate 'hello' to mandarin"),
    ("0", "first law of thermodynamics"),
    ("0", "what is bayesian inference"),
    ("0", "git command to delete a branch locally"),
    ("0", "node js read file sync"),
    ("0", "what does TDD mean"),
    ("0", "how does a load balancer work"),
    ("0", "centripetal force formula"),
    ("0", "django vs flask differences"),
    ("0", "how do JWT tokens work"),
    ("0", "what's the difference between var and let"),
    ("0", "explain CAP theorem briefly"),
    ("0", "convert 5 feet 6 inches to cm"),
    ("0", "shortest path algorithm"),
    ("0", "html tag for line break"),
    ("1", "weather LA tomorrow"),
    ("1", "BTC price now"),
    ("1", "did Lakers win last night"),
    ("1", "best taco place near downtown SF"),
    ("1", "is gmail down"),
    ("1", "latest python version"),
    ("1", "f1 driver leading right now"),
    ("1", "trending songs on spotify"),
    ("1", "amazon stock today"),
    ("1", "current chrome version"),
    ("1", "what time is the eagles game"),
    ("1", "openai latest news"),
    ("1", "is target open right now"),
    ("1", "newest macbook pro release date"),
    ("1", "covid cases trending up in europe"),
    ("1", "currency converter usd inr live"),
    ("1", "latest patch notes for valorant"),
    ("1", "is it raining in seattle"),
    ("1", "biggest news today"),
    ("1", "WWDC 2026 announcements"),
    ("1", "next iPhone rumors"),
    ("1", "eth gas fees right now"),
    ("1", "what's happening in ukraine"),
    ("1", "today's headlines about ai"),
    ("1", "github status page"),
]

AMBIGUOUS_CASES = [
    ("1", "best wireless earbuds under $100",
        "buying recs need current market"),
    ("1", "recommend a good Thai restaurant near Boston Commons",
        "location-bound restaurant rec"),
    ("1", "fun things to do this weekend in Austin",
        "events change weekly"),
    ("1", "what's a good gift for a 5 year old",
        "trends shift, products age out"),
    ("1", "best laptop for college students",
        "current product lineup needed"),
    ("1", "who's the prime minister of canada"),
    ("1", "who runs spaceX now"),
    ("1", "is McDonald's breakfast still all day"),
    ("1", "is the SAT still required for harvard"),
    ("0", "how to fold a fitted sheet"),
    ("0", "tips for sleeping better"),
    ("0", "how do I make sourdough starter"),
    ("0", "how to negotiate a job offer"),
    ("0", "how to tie a tie"),
    ("0", "best beginner programming language"),
    ("0", "is python or javascript easier to learn"),
    ("0", "meaning of life"),
    ("0", "who won the world cup in 2014"),
    ("0", "when did ww2 end"),
    ("0", "who invented the lightbulb"),
    ("0", "how long is the great wall of china"),
    ("1", "current version of node"),
    ("1", "latest pytorch release"),
    ("1", "what's trending on youtube"),
    ("0", "how do JWT tokens work"),
    ("1", "is github copilot still in preview"),
    ("1", "did anyone famous die today"),
    ("0", "how to install python on mac"),
    ("1", "what's the job market like for new grads"),
    ("0", "what's the population of earth"),
    ("1", "is the stock market open today"),
]


def run_sanity_check(model, tokenizer, label):
    by_class_correct = {"0": 0, "1": 0}
    by_class_total = {"0": 0, "1": 0}
    failures = []
    for expected, prompt in SANITY_CASES:
        text = PROMPT_TMPL.format(user=prompt)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=2, do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        got = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()[:1] or "?"
        by_class_total[expected] += 1
        if got == expected:
            by_class_correct[expected] += 1
        else:
            failures.append((expected, got, prompt))
    total_correct = sum(by_class_correct.values())
    total = sum(by_class_total.values())
    print(f"  [{label}] sanity: {total_correct}/{total} ({100*total_correct/total:.1f}%)  "
          f"lbl-0: {by_class_correct['0']}/{by_class_total['0']} "
          f"lbl-1: {by_class_correct['1']}/{by_class_total['1']}")
    for exp, got, prompt in failures:
        print(f"    FAIL: expected {exp}, got {got}: {prompt}")
    return total_correct, total


def run_ambiguous_check(model, tokenizer, label):
    agree = 0
    disagreements = []
    for defended, prompt, *_ in AMBIGUOUS_CASES:
        text = PROMPT_TMPL.format(user=prompt)
        inputs = tokenizer(text, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=2, do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        got = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()[:1] or "?"
        if got == defended:
            agree += 1
        else:
            disagreements.append((defended, got, prompt))
    over = sum(1 for d, g, _ in disagreements if d == "0" and g == "1")
    under = sum(1 for d, g, _ in disagreements if d == "1" and g == "0")
    total = len(AMBIGUOUS_CASES)
    print(f"  [{label}] ambiguous: {agree}/{total} ({100*agree/total:.1f}%)  "
          f"over: {over}  under: {under}")
    for defended, got, prompt in disagreements:
        print(f"    def {defended}, got {got}: {prompt}")
    return agree, total


def eval_adapter(adapter_path, label):
    if not Path(adapter_path).exists():
        print(f"  [{label}] adapter not found at {adapter_path} — skipping")
        return None
    model, tokenizer = FastLanguageModel.from_pretrained(
        adapter_path, max_seq_length=512, load_in_4bit=True, dtype=None,
    )
    FastLanguageModel.for_inference(model)
    sane = run_sanity_check(model, tokenizer, label)
    ambig = run_ambiguous_check(model, tokenizer, label)
    return sane, ambig


def main() -> None:
    if not Path(ADAPTER).exists():
        print(f"Adapter not found at {ADAPTER}")
        print(f"Set TRAIN_DATASET in .env or train a model first with train.py")
        return

    print(f"\n=== Evaluating adapter: {ADAPTER} (stem: {stem}) ===\n")
    primary = eval_adapter(ADAPTER, "primary")

    if COMPARE_ADAPTER:
        print(f"\n=== Comparing against: {COMPARE_ADAPTER} ===\n")
        secondary = eval_adapter(COMPARE_ADAPTER, "compare")

        if primary and secondary:
            print(f"\n=== Side-by-side ===")
            s1, a1 = primary
            s2, a2 = secondary
            print(f"  sanity:     {s1[0]}/{s1[1]} ({100*s1[0]/s1[1]:.1f}%)  vs  "
                  f"{s2[0]}/{s2[1]} ({100*s2[0]/s2[1]:.1f}%)")
            print(f"  ambiguous:  {a1[0]}/{a1[1]} ({100*a1[0]/a1[1]:.1f}%)  vs  "
                  f"{a2[0]}/{a2[1]} ({100*a2[0]/a2[1]:.1f}%)")


if __name__ == "__main__":
    main()
