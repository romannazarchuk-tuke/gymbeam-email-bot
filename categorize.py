"""Label every email in data/emails.csv and write emails_categorized.csv.

Uses the same flags and classifier as the chatbot. Prints counts and, if
data/gold_labels.csv is filled in, the agreement with the manual gold set.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from src.classifier import classify
from src.config import settings
from src.csv_output import save_csv
from src.guardrails import compute_flags

EMAILS_PATH = Path("data/emails.csv")
GOLD_PATH = Path("data/gold_labels.csv")
OUTPUT_PATH = Path("emails_categorized.csv")
LIMIT_OUTPUT_PATH = Path("emails_categorized.limit.csv")  # git-ignored; --limit never touches OUTPUT_PATH

UNKNOWN = "unknown"
MAX_LLM_UNAVAILABLE_IN_A_ROW = 3  # e.g. the daily free-tier quota is used up


def label_email(row) -> dict:
    flags = compute_flags(f"{row.subject}\n{row.email_text}")
    result = classify(row.subject, row.email_text)
    return {
        "id": row.id,
        "subject": row.subject,
        "email_text": row.email_text,
        "category": result.category.value if result.category else UNKNOWN,
        "kind": result.kind or "",  # only the LLM labels it
        "category_reason": result.reason,
        "detected_language": result.language,
        "order_numbers": ";".join(flags.order_numbers),
        "legal_flag": flags.legal,
        "angry_flag": flags.angry or result.angry,  # regex OR LLM, as in respond()
        "health_flag": flags.health or result.health,  # regex OR LLM, as in respond()
        "classified_by": result.source,
        "_llm_error": result.llm_error,  # not written to the CSV
    }


def print_gold_agreement(labeled: pd.DataFrame) -> None:
    if not GOLD_PATH.exists():
        return
    gold = pd.read_csv(GOLD_PATH).dropna(subset=["my_category"])
    merged = gold[["id", "my_category"]].merge(
        labeled[["id", "category", "category_reason"]], on="id"
    )
    if merged.empty:
        print("\nGold set: no labeled gold emails in this run.")
        return

    agree = (merged["my_category"] == merged["category"]).sum()
    print(f"\nGold set agreement: {agree}/{len(merged)}")
    disagreements = merged[merged["my_category"] != merged["category"]]
    if not disagreements.empty:
        print(f"\n{'id':>4}  {'mine':<20} {'model':<20} model reason")
        for row in disagreements.itertuples():
            print(f"{row.id:>4}  {row.my_category:<20} {row.category:<20} {row.category_reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="label only the first N emails")
    args = parser.parse_args()

    emails = pd.read_csv(EMAILS_PATH)
    output_path = OUTPUT_PATH
    if args.limit:
        emails = emails.head(args.limit)
        output_path = LIMIT_OUTPUT_PATH
    print(f"Labeling {len(emails)} emails (LLM: {settings.LLM_MODEL if settings.llm_enabled else 'off'})")

    rows = []
    unavailable_in_a_row = 0
    for i, email in enumerate(emails.itertuples(), start=1):
        row = label_email(email)
        rows.append(row)
        print(f"[{i}/{len(emails)}] id={row['id']} -> {row['category']} ({row['classified_by']})")

        error = row["_llm_error"] or ""
        if error.startswith("llm_unavailable"):
            unavailable_in_a_row += 1
            print(f"    LLM failed: {error}")
            if unavailable_in_a_row >= MAX_LLM_UNAVAILABLE_IN_A_ROW:
                # Do not fill the rest with rules silently, and keep any previous full output.
                sys.exit(
                    f"\nABORTED: LLM unavailable {unavailable_in_a_row} times in a row "
                    f"(last error: {error}). Processed {i}/{len(emails)}. "
                    f"{output_path} was NOT written."
                )
        else:
            unavailable_in_a_row = 0

        if settings.llm_enabled and i < len(emails):
            time.sleep(settings.LLM_REQUEST_DELAY_SECONDS)

    labeled = pd.DataFrame(rows).drop(columns="_llm_error")
    saved = save_csv(labeled, output_path)
    print(f"\nSaved {saved} ({len(labeled)} rows)")

    print("\nCount per category:")
    print(labeled["category"].value_counts().to_string())
    print("\nCount per classified_by:")
    print(labeled["classified_by"].value_counts().to_string())
    print_gold_agreement(labeled)


if __name__ == "__main__":
    main()
