"""Generate a reply for every customer-reply email in emails_categorized.csv and write data/reply_eval.csv.

Category and kind come from the CSV (no reclassification, to save quota). Each row has the template
body next to the generated body and the last rejected body (bodies only), the full reply as the customer gets it (final_text),
the agent note, the generation model, plus empty reviewer_ok / reviewer_note columns for the manual review.
Cancellation emails call the live mock orders API (it is stateless, so this is harmless).

--revalidate  no LLM calls: run the current validator over every generated_text in data/reply_eval.csv.
--ids 33,31   regenerate only these rows in place; all other rows (and the reviewer columns) stay unchanged.
A full run never replaces an existing data/reply_eval.csv: it writes data/reply_eval.new.csv unless --overwrite.
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import settings
from src.csv_output import save_csv
from src.guardrails import compute_flags
from src.reply_validator import validate_body
from src.responder import respond
from src.taxonomy import Category

INPUT_PATH = Path("emails_categorized.csv")
OUTPUT_PATH = Path("data/reply_eval.csv")
LIMIT_OUTPUT_PATH = Path("data/reply_eval.limit.csv")  # git-ignored; --limit never touches OUTPUT_PATH
# git-ignored; a full run writes here when OUTPUT_PATH (with the manual review) exists and --overwrite is not given
NEW_OUTPUT_PATH = Path("data/reply_eval.new.csv")

MAX_LLM_UNAVAILABLE_IN_A_ROW = 3  # e.g. the daily free-tier quota is used up
FIXED_TEMPLATE = "-"  # action of a reply with no generation step (ask for order number, missing item, ...)
FACTS_SEP = "; "
COLUMNS = [
    "id", "category", "kind", "action", "reply_source", "model", "attempts", "validator_reasons", "facts",
    "template_text", "generated_text", "rejected_text", "final_text", "agent_note", "reviewer_ok", "reviewer_note",
]
REVIEWER_COLUMNS = ["reviewer_ok", "reviewer_note"]
CATEGORIES = {category.value for category in Category}


def _angry(email) -> bool:
    """angry_flag from the CSV (regex OR LLM); classify() does not run, so the LLM's label comes from here."""
    return str(getattr(email, "angry_flag", "")) == "True"


def _health(email) -> bool:
    """health_flag from the CSV (regex OR LLM), for the same reason as _angry()."""
    return str(getattr(email, "health_flag", "")) == "True"


def _llm_unavailable(result) -> bool:
    texts = [*result.validator_reasons, result.reason]
    return any("llm_unavailable" in text for text in texts)


def _used_llm(result, category: Category) -> bool:
    """Generation ran, or the general FAQ picker asked the LLM for an entry."""
    return bool(result.generation and result.generation.attempts) or category is Category.GENERAL_FAQ


def eval_row(email, category: str, kind: str, result, model: str) -> dict:
    """model is recorded only for rows where generation actually ran."""
    gen = result.generation
    return {
        "id": email.id,
        "category": category,
        "kind": kind,
        "action": gen.action if gen else FIXED_TEMPLATE,
        "reply_source": result.reply_source,
        "model": model if gen and gen.attempts else "",
        "attempts": gen.attempts if gen else 0,
        "validator_reasons": "; ".join(result.validator_reasons),
        "facts": FACTS_SEP.join(gen.facts) if gen else "",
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


def load_emails() -> pd.DataFrame:
    emails = pd.read_csv(INPUT_PATH, keep_default_na=False)
    if "kind" not in emails.columns:
        print(f"NOTE: {INPUT_PATH} has no 'kind' column (old categorize run): kind is empty for every email.")
        emails["kind"] = ""
    return emails


def revalidate(evaluated: pd.DataFrame, emails: pd.DataFrame) -> list[tuple[int, list[str]]]:
    """(id, reasons) for every generated body the current validator rejects. No LLM calls.
    The validator gets what respond() gave it: subject + text, and order numbers found in them."""
    texts = emails.set_index("id")
    rejected = []
    for row in evaluated.itertuples():
        if not row.generated_text:
            continue
        full = f"{texts.at[row.id, 'subject']}\n{texts.at[row.id, 'email_text']}"
        facts = row.facts.split(FACTS_SEP) if row.facts else []
        order_numbers = compute_flags(full).order_numbers
        reasons = validate_body(row.generated_text, row.action, facts, order_numbers, full)
        if reasons:
            rejected.append((row.id, reasons))
    return rejected


def check_model(evaluated: pd.DataFrame, model: str) -> None:
    """Exit unless every recorded generation model equals `model`: one table, one model."""
    if "model" not in evaluated.columns:
        sys.exit(
            f"{OUTPUT_PATH} has no 'model' column: the model of its rows is unknown. "
            "Run a full evaluation first."
        )
    recorded = sorted({m for m in evaluated["model"] if m})
    if any(m != model for m in recorded):
        sys.exit(
            f"Generation model {model!r} differs from the one in {OUTPUT_PATH} ({', '.join(recorded)}): "
            "mixing models in one table is not allowed. Run a full evaluation instead."
        )


def regenerate(evaluated: pd.DataFrame, emails: pd.DataFrame, ids: list[int], model: str) -> pd.DataFrame:
    """A copy of `evaluated` with the rows of `ids` regenerated; reviewer columns are kept.
    An id without a row (it was an agent message before) gets a new row if it is now a customer reply."""
    check_model(evaluated, model)
    by_id = {email.id: email for email in emails.itertuples()}
    unknown = sorted(set(ids) - set(by_id))
    if unknown:
        sys.exit(f"ids not in {INPUT_PATH}: {', '.join(map(str, unknown))}")

    rows = evaluated.to_dict("records")
    for n, email_id in enumerate(ids):
        email = by_id[email_id]
        if email.category not in CATEGORIES:
            print(f"id={email_id}: category {email.category!r}, escalated anyway, skipped")
            continue
        category = Category(email.category)
        result = respond(
            email.subject, email.email_text, category=category, kind=email.kind or None,
            angry=_angry(email), health=_health(email),
        )
        position = next((i for i, row in enumerate(rows) if row["id"] == email_id), None)
        old = rows[position] if position is not None else None
        if _llm_unavailable(result):
            print(f"id={email_id}: LLM unavailable, row unchanged")
        elif result.kind != "customer_reply":
            print(f"id={email_id}: agent message ({result.reason}), {'row unchanged' if old else 'no row'}")
        else:
            new = eval_row(email, email.category, email.kind, result, model)
            if old:
                new.update({column: old[column] for column in REVIEWER_COLUMNS})
                rows[position] = new
            else:  # before the first row with a larger id: an id-sorted table stays sorted
                at = next((i for i, row in enumerate(rows) if row["id"] > email_id), len(rows))
                rows.insert(at, new)
            print(f"id={email_id} {email.category} -> {result.reply_source}{'' if old else ' (new row)'}")
        if _used_llm(result, category) and n < len(ids) - 1:
            time.sleep(settings.LLM_REQUEST_DELAY_SECONDS)
    return pd.DataFrame(rows, columns=COLUMNS)


def full_run_path(limit: int | None, overwrite: bool) -> Path:
    """Never overwrite the reviewed OUTPUT_PATH by accident."""
    if limit:
        return LIMIT_OUTPUT_PATH
    if OUTPUT_PATH.exists() and not overwrite:
        print(
            f"NOTE: {OUTPUT_PATH} exists (it may hold the manual review): writing {NEW_OUTPUT_PATH} instead. "
            "Use --overwrite to replace it."
        )
        return NEW_OUTPUT_PATH
    return OUTPUT_PATH


def run_full(emails: pd.DataFrame, limit: int | None, overwrite: bool = False) -> None:
    output_path = full_run_path(limit, overwrite)
    rows = []
    unavailable_in_a_row = 0
    for email in emails.itertuples():
        if email.category not in CATEGORIES:  # "unknown": escalated anyway
            continue
        category = Category(email.category)
        result = respond(
            email.subject, email.email_text, category=category, kind=email.kind or None,
            angry=_angry(email), health=_health(email),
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
            rows.append(eval_row(email, email.category, email.kind, result, settings.generation_model))
            print(f"[{len(rows)}] id={email.id} {email.category} -> {result.reply_source}")
        if _used_llm(result, category):
            time.sleep(settings.LLM_REQUEST_DELAY_SECONDS)
        if limit and len(rows) >= limit:
            break

    evaluated = pd.DataFrame(rows, columns=COLUMNS)
    saved = save_csv(evaluated, output_path)
    print(f"\nSaved {saved} ({len(evaluated)} rows)")
    print_summary(evaluated)


def _parse_ids(text: str) -> list[int]:
    try:
        return [int(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated ids, got {text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="stop after N customer replies")
    mode.add_argument("--revalidate", action="store_true", help="re-check generated bodies, no LLM calls")
    mode.add_argument("--ids", type=_parse_ids, help="regenerate only these rows, e.g. 33,31")
    parser.add_argument(
        "--overwrite", action="store_true", help=f"a full run may replace an existing {OUTPUT_PATH}"
    )
    args = parser.parse_args()
    if args.overwrite and (args.limit or args.revalidate or args.ids):
        parser.error("--overwrite only applies to a full run")

    emails = load_emails()
    if args.revalidate:
        evaluated = pd.read_csv(OUTPUT_PATH, keep_default_na=False)
        rejected = revalidate(evaluated, emails)
        checked = (evaluated["generated_text"] != "").sum()
        print(f"Generated bodies checked: {checked}; rejected by the current validator: {len(rejected)}")
        for email_id, reasons in rejected:
            print(f"  id={email_id}: {'; '.join(reasons)}")
        return

    if not settings.llm_enabled:
        sys.exit("LLM is not configured (.env): there is nothing to evaluate.")
    if args.ids:
        evaluated = pd.read_csv(OUTPUT_PATH, keep_default_na=False)
        updated = regenerate(evaluated, emails, args.ids, settings.generation_model)
        saved = save_csv(updated, OUTPUT_PATH)
        print(f"\nSaved {saved} ({len(args.ids)} ids requested, {len(updated)} rows in total)")
        return
    run_full(emails, args.limit, args.overwrite)


if __name__ == "__main__":
    main()
