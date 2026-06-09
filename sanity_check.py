"""
Held-out evaluation, 50 cases. Phrasings deliberately match how real users type
queries to an AI assistant — short, casual, fragmented, mixed-domain — rather
than my textbook author voice. None of these prompts appear in dataset.jsonl.
"""

import os

from dotenv import load_dotenv
load_dotenv()

from unsloth import FastLanguageModel

import torch

OUTPUT_BASE = os.getenv("OUTPUT_BASE_DIR", "/games/finetuned_model")
ADAPTER = f"{OUTPUT_BASE}/router_lora"

PROMPT_TMPL = """System: You are an intent router. Decide whether the user prompt requires a live web search for up-to-date information. Output exactly 0 for No Search, or 1 for Search. Do not output anything else.

User: {user}
Output: """

CASES = [
    # ── label 0 ── general knowledge / code / math / how-to / definitions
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

    # ── label 1 ── live data / time-sensitive / location-specific / current state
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


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        ADAPTER, max_seq_length=512, load_in_4bit=True, dtype=None,
    )
    FastLanguageModel.for_inference(model)

    by_class_correct = {"0": 0, "1": 0}
    by_class_total = {"0": 0, "1": 0}
    failures = []

    print(f"\n{'exp':<4} {'got':<4} {'prompt'}")
    print("-" * 90)
    for expected, prompt in CASES:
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
            mark = "✓"
        else:
            mark = "✗"
            failures.append((expected, got, prompt))
        print(f" {expected}    {got}   {mark}  {prompt}")

    total_correct = sum(by_class_correct.values())
    total = sum(by_class_total.values())
    print("-" * 90)
    print(f"overall:     {total_correct}/{total}   ({100*total_correct/total:.1f}%)")
    print(f"label-0:     {by_class_correct['0']}/{by_class_total['0']}   ({100*by_class_correct['0']/by_class_total['0']:.1f}%)")
    print(f"label-1:     {by_class_correct['1']}/{by_class_total['1']}   ({100*by_class_correct['1']/by_class_total['1']:.1f}%)")
    if failures:
        print("\nfailures:")
        for exp, got, prompt in failures:
            print(f"  expected {exp}, got {got}: {prompt}")


if __name__ == "__main__":
    main()
