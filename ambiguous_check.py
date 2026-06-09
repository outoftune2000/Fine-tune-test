"""
Ambiguous-case probe. Prompts with no obvious time marker but practical answers
often need fresh data. The "defended" label is the one I'd argue for; failures
here reveal where the boundary is, which is the real signal.

Phrasings are deliberately realistic / casual, matching real assistant usage.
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

# (defended_label, prompt, rationale)
CASES = [
    # ── recommendations imply current market / availability ──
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

    # ── office-holders / live state ──
    ("1", "who's the prime minister of canada"),
    ("1", "who runs spaceX now"),
    ("1", "is McDonald's breakfast still all day"),
    ("1", "is the SAT still required for harvard"),

    # ── procedure: stable enough to answer from pretraining ──
    ("0", "how to fold a fitted sheet"),
    ("0", "tips for sleeping better"),
    ("0", "how do I make sourdough starter"),
    ("0", "how to negotiate a job offer"),
    ("0", "how to tie a tie"),

    # ── opinion / general / philosophical ──
    ("0", "best beginner programming language"),
    ("0", "is python or javascript easier to learn"),
    ("0", "meaning of life"),

    # ── historical fact firmly in pretraining ──
    ("0", "who won the world cup in 2014"),
    ("0", "when did ww2 end"),
    ("0", "who invented the lightbulb"),
    ("0", "how long is the great wall of china"),

    # ── version / state-of-the-world that drifts ──
    ("1", "current version of node"),
    ("1", "latest pytorch release"),
    ("1", "what's trending on youtube"),

    # ── borderline by phrasing ──
    ("0", "how do JWT tokens work"),               # protocol, stable
    ("1", "is github copilot still in preview"),   # product state
    ("1", "did anyone famous die today"),          # current events
    ("0", "how to install python on mac"),         # general procedure (vs "latest python")
    ("1", "what's the job market like for new grads"),
    ("0", "what's the population of earth"),       # known approximate
    ("1", "is the stock market open today"),
]


def main() -> None:
    model, tokenizer = FastLanguageModel.from_pretrained(
        ADAPTER, max_seq_length=512, load_in_4bit=True, dtype=None,
    )
    FastLanguageModel.for_inference(model)

    agree = 0
    disagreements = []

    print(f"\n{'def':<4} {'got':<4} {'prompt'}")
    print("-" * 100)
    for defended, prompt, *rest in CASES:
        rationale = rest[0] if rest else ""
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
            mark = "≈"
        else:
            mark = "·"
            disagreements.append((defended, got, prompt, rationale))
        print(f" {defended}    {got}   {mark}  {prompt}")
    print("-" * 100)
    print(f"agreement with defended label: {agree}/{len(CASES)}   ({100*agree/len(CASES):.1f}%)")

    over = sum(1 for d, g, _, _ in disagreements if d == "0" and g == "1")
    under = sum(1 for d, g, _, _ in disagreements if d == "1" and g == "0")
    print(f"  over-routes to search (def 0, got 1): {over}")
    print(f"  under-routes (def 1, got 0):          {under}")

    if disagreements:
        print("\ndisagreements:")
        for defended, got, prompt, rationale in disagreements:
            print(f"  def {defended}, got {got}: {prompt}")
            if rationale:
                print(f"     why I picked {defended}: {rationale}")


if __name__ == "__main__":
    main()
