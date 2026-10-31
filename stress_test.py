"""Stress test: run the chatbot on data/stress_emails.csv (new emails written blind) and write data/stress_eval.csv.

Same call as `chatbot.py --text`: respond("", email_text). LLM mode with the delay from .env; cancellation
emails call the live mock orders API (stateless, harmless). api_called records every order number sent to it.
pass / note are filled in by hand after the run (the reviewer's judgement against `expected`).

--ids S004,S017  rerun only these rows in place; their pass / note are cleared, all other rows stay unchanged.
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

import src.responder as responder
from chatbot import format_result
from src.config import settings
from src.csv_output import save_csv

INPUT_PATH = Path("data/stress_emails.csv")
OUTPUT_PATH = Path("data/stress_eval.csv")
COLUMNS = ["id", "email_text", "expected", "kind", "category", "text", "api_called", "pass", "note"]


def run_one(email_text: str) -> dict:
    """The chatbot's result plus the order numbers that reached the orders API."""
    called: list[str] = []
    real_cancel = responder.cancel_order

    def recording_cancel(order_number: str):
        called.append(order_number)
        return real_cancel(order_number)

    responder.cancel_order = recording_cancel
    try:
        result = responder.respond("", email_text)
    finally:
        responder.cancel_order = real_cancel
    return {
        "kind": result.kind,
        "category": result.category or "",
        "text": format_result(result, debug=True),
        "api_called": "; ".join(called),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ids", help="rerun only these ids, e.g. S004,S017")
    args = parser.parse_args()
    if not settings.llm_enabled:
        sys.exit("LLM is not configured (.env): the stress test runs in LLM mode.")

    emails = pd.read_csv(INPUT_PATH, keep_default_na=False)
    if args.ids:
        ids = [part.strip() for part in args.ids.split(",") if part.strip()]
        rows = pd.read_csv(OUTPUT_PATH, keep_default_na=False).set_index("id")
        missing = sorted(set(ids) - set(rows.index))
        if missing:
            sys.exit(f"ids not in {OUTPUT_PATH}: {', '.join(missing)}")
    else:
        ids = list(emails["id"])
        rows = pd.DataFrame(columns=COLUMNS).set_index("id")

    by_id = emails.set_index("id")
    for n, email_id in enumerate(ids):
        email = by_id.loc[email_id]
        out = run_one(email["email_text"])
        rows.loc[email_id, COLUMNS[1:]] = [
            email["email_text"], email["expected"], out["kind"], out["category"], out["text"],
            out["api_called"], "", "",
        ]
        print(f"[{n + 1}/{len(ids)}] {email_id} {out['kind']} {out['category'] or '-'}"
              + (f" api={out['api_called']}" if out["api_called"] else ""))
        if n < len(ids) - 1:
            time.sleep(settings.LLM_REQUEST_DELAY_SECONDS)

    saved = save_csv(rows.reset_index()[COLUMNS], OUTPUT_PATH)
    print(f"\nSaved {saved} ({len(rows)} rows)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
