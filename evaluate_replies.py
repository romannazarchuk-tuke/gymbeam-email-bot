"""Generate a reply for every customer-reply email in emails_categorized.csv and write data/reply_eval.csv.

Category and kind come from the CSV (no reclassification, to save quota). Each row has the template
body next to the generated body and the last rejected body (bodies only), the full reply as the customer gets it (final_text),
the agent note, plus empty reviewer_ok / reviewer_note columns for the manual review.
Cancellation emails call the live mock orders API (it is stateless, so this is harmless).
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import settings
from src.csv_output import save_csv
from src.responder import respond
from src.taxonomy import Category

INPUT_PATH = Path("emails_categorized.csv")
OUTPUT_PATH = Path("data/reply_eval.csv")
LIMIT_OUTPUT_PATH = Path("data/reply_eval.limit.csv")  # git-ignored; --limit never touches OUTPUT_PATH

MAX_LLM_UNAVAILABLE_IN_A_ROW = 3  # e.g. the daily free-tier quota is used up
FIXED_TEMPLATE = "-"  # action of a reply with no generation step (ask for order number, missing item, ...)
COLUMNS = [
    "id", "category", "kind", "action", "reply_source", "attempts", "validator_reasons", "facts",
    "template_text", "generated_text", "rejected_text", "final_text", "agent_note", "reviewer_ok", "reviewer_note",
]
CATEGORIES = {category.value for category in Category}


def _llm_unavailable(result) -> bool:
    texts = [*result.validator_reasons, result.reason]
    return any("llm_unavailable" in text for text in texts)


def _used_llm(result, category: Category) -> bool:
    """Generation ran, or the general FAQ picker asked the LLM for an entry."""
    return bool(result.generation and result.generation.attempts) or category is Category.GENERAL_FAQ


def eval_row(email, category: str, kind: str, result) -> dict:
    gen = result.generation
    return {
        "id": email.id,
        "category": category,
        "kind": kind,
        "action": gen.action if gen else FIXED_TEMPLATE,
        "reply_source": result.reply_source,
        "attempts": gen.attempts if gen else 0,
        "validator_reasons": "; ".join(result.validator_reasons),
        "facts": "; ".join(gen.facts) if gen else "",
        "template_text": gen.template if gen else result.body,
        "generated_text": (gen.generated or "") if gen else "",
        "rejected_text": (gen.rejected or "") if gen else "",
        "final_text": result.text,
        "agent_note": result.agent_note or "",
        "reviewer_ok": "",
        "reviewer_note": "",
    }


def print_summary(rows: pd.DataFrame) -> None:
    total = len(rows)
    print(f"\nCustomer replies: {total}")
    if not total:
        return
    for source, count in rows["reply_source"].value_counts().items():
        print(f"  {source}: {count} ({count / total:.0%})")

    reasons = Counter(
        reason for cell in rows["validator_reasons"] if cell for reason in cell.split("; ")
    )
    print("\nValidator reasons (rejected bodies, incl. ones fixed by the retry):")
    for reason, count in reasons.most_common():
        print(f"  {count:>3}  {reason}")
    if not reasons:
        print("  none")

    generated = rows[rows["attempts"] > 0]
    if not generated.empty:
        print(f"\nAverage attempts (replies with a generation step): {generated['attempts'].mean():.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="stop after N customer replies")
    args = parser.parse_args()

    if not settings.llm_enabled:
        sys.exit("LLM is not configured (.env): there is nothing to evaluate.")

    emails = pd.read_csv(INPUT_PATH, keep_default_na=False)
    if "kind" not in emails.columns:
        print(f"NOTE: {INPUT_PATH} has no 'kind' column (old categorize run): kind is empty for every email.")
        emails["kind"] = ""
    output_path = LIMIT_OUTPUT_PATH if args.limit else OUTPUT_PATH

    rows = []
    unavailable_in_a_row = 0
    for email in emails.itertuples():
        if email.category not in CATEGORIES:  # "unknown": escalated anyway
            continue
        category = Category(email.category)
        result = respond(
            email.subject, email.email_text, category=category, kind=email.kind or None
        )

        if _llm_unavailable(result):
            unavailable_in_a_row += 1
            print(f"id={email.id}: LLM unavailable ({result.validator_reasons or result.reason})")
            if unavailable_in_a_row >= MAX_LLM_UNAVAILABLE_IN_A_ROW:
                sys.exit(
                    f"\nABORTED: LLM unavailable {unavailable_in_a_row} times in a row. "
                    f"{output_path} was NOT written."
                )
        else:
            unavailable_in_a_row = 0

        if result.kind == "customer_reply":
            rows.append(eval_row(email, email.category, email.kind, result))
            print(f"[{len(rows)}] id={email.id} {email.category} -> {result.reply_source}")
        if _used_llm(result, category):
            time.sleep(settings.LLM_REQUEST_DELAY_SECONDS)
        if args.limit and len(rows) >= args.limit:
            break

    evaluated = pd.DataFrame(rows, columns=COLUMNS)
    saved = save_csv(evaluated, output_path)
    print(f"\nSaved {saved} ({len(evaluated)} rows)")
    print_summary(evaluated)


if __name__ == "__main__":
    main()
