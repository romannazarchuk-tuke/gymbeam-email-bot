"""evaluate_replies.py: --revalidate (no LLM) and --ids (regenerate rows in place, one model per table)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

import evaluate_replies as ev
from src.config import Settings
from src.reply_validator import RETURN_ADDRESS
from src.responder import BotResult, Generation

EMAILS_PATH = Path(__file__).resolve().parent.parent / "data" / "emails.csv"
MODEL = "gen-model"
RETURN_BODY = (
    f"Tovar nám môžeš vrátiť: pošli ho na adresu {RETURN_ADDRESS} "
    "a na balík napíš „Vratka“ a číslo objednávky 91756."
)
REFUSAL = " S objednaním kuriéra ti nevieme pomôcť."  # the rejected sentence of id 33


@pytest.fixture
def emails() -> pd.DataFrame:
    """Real emails 12, 33, 68 with the labels evaluate_replies.py reads from emails_categorized.csv."""
    data = pd.read_csv(EMAILS_PATH).set_index("id").loc[[12, 33, 68]].reset_index()
    data["category"] = ["order_cancellation", "return_refund", "order_cancellation"]
    data["kind"] = ""
    return data


def row(email_id: int, **fields) -> dict:
    base: dict[str, object] = {column: "" for column in ev.COLUMNS}
    base.update(id=email_id, category="return_refund", action="return", reply_source="generated",
                model=MODEL, attempts=1, generated_text=RETURN_BODY)
    base.update(fields)
    return base


def table(*rows: dict) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=ev.COLUMNS)


# --- --revalidate -------------------------------------------------------------

def test_revalidate_lists_only_bodies_the_current_rules_reject(emails):
    evaluated = table(
        row(33, generated_text=RETURN_BODY + REFUSAL),
        row(12, category="order_cancellation", action="cancelled", facts="45,99; €",
            generated_text="Tvoja objednávka 45726 bola zrušená. Vrátime ti 45,99 €."),
        row(68, action="-", reply_source="template", model="", attempts=0, generated_text=""),
    )
    assert ev.revalidate(evaluated, emails) == [(33, ["refusal:nevieme"])]


def test_revalidate_uses_order_numbers_from_the_email(emails):
    # id 33 has order 91756; a body without it is missing it.
    body = f"Tovar nám môžeš vrátiť: pošli ho na adresu {RETURN_ADDRESS} a na balík napíš „Vratka“."
    assert ev.revalidate(table(row(33, generated_text=body)), emails) == [(33, ["missing:order:91756"])]


# --- --ids --------------------------------------------------------------------

class FakeRespond:
    def __init__(self, body: str):
        self.body = body
        self.subjects: list[str] = []
        self.angry: list[bool] = []
        self.health: list[bool] = []

    def __call__(self, subject, text, category=None, kind=None, angry=False, health=False):
        self.subjects.append(subject)
        self.angry.append(angry)
        self.health.append(health)
        gen = Generation(action="return", facts=[], template=RETURN_BODY, generated=self.body, attempts=1)
        return BotResult(kind="customer_reply", text=f"Ahoj,\n\n{self.body}\n\nTím zákazníckej podpory", body=self.body,
                         category=category.value, reason="return instructions",
                         reply_source="generated", generation=gen)


def test_ids_regenerate_only_those_rows_and_keep_reviewer_columns(monkeypatch, emails):
    fake = FakeRespond("Nové telo.")
    monkeypatch.setattr(ev, "respond", fake)
    evaluated = table(
        row(33, generated_text="staré", reviewer_ok="no", reviewer_note="invented refusal"),
        row(12, category="order_cancellation", generated_text="nechať", reviewer_ok="yes"),
    )
    updated = ev.regenerate(evaluated, emails, [33], MODEL)

    assert len(fake.subjects) == 1  # respond() ran for id 33 only
    new = updated.set_index("id").loc[33]
    assert (new.generated_text, new.model, new.final_text) == ("Nové telo.", MODEL, "Ahoj,\n\nNové telo.\n\nTím zákazníckej podpory")
    assert (new.reviewer_ok, new.reviewer_note) == ("no", "invented refusal")
    assert updated.set_index("id").loc[12].to_dict() == evaluated.set_index("id").loc[12].to_dict()
    assert list(updated["id"]) == [33, 12]  # order unchanged


@pytest.mark.parametrize("recorded", ["other-model", ""])
def test_ids_refuses_a_different_model(monkeypatch, emails, recorded):
    monkeypatch.setattr(ev, "respond", lambda *a, **k: pytest.fail("respond() ran"))
    evaluated = table(row(33, model="other-model"), row(12, model=recorded))
    with pytest.raises(SystemExit, match="mixing models"):
        ev.regenerate(evaluated, emails, [33], MODEL)


def test_ids_refuses_a_table_without_model_column(monkeypatch, emails):
    monkeypatch.setattr(ev, "respond", lambda *a, **k: pytest.fail("respond() ran"))
    evaluated = table(row(33)).drop(columns="model")
    with pytest.raises(SystemExit, match="no 'model' column"):
        ev.regenerate(evaluated, emails, [33], MODEL)


def test_ids_refuses_unknown_ids(monkeypatch, emails):
    monkeypatch.setattr(ev, "respond", lambda *a, **k: pytest.fail("respond() ran"))
    with pytest.raises(SystemExit, match="ids not in"):
        ev.regenerate(table(row(33)), emails, [33, 999], MODEL)


def test_ids_pass_the_csv_angry_flag(monkeypatch, emails):
    # classify() does not run with the CSV labels, so the LLM's angry label must come from the CSV.
    emails["angry_flag"] = [False, True, False]  # id 33 angry (e.g. only by the LLM)
    fake = FakeRespond("Nové telo.")
    monkeypatch.setattr(ev, "respond", fake)
    ev.regenerate(table(row(33), row(12, category="order_cancellation")), emails, [33, 12], MODEL)
    assert fake.angry == [True, False]


def test_ids_pass_the_csv_health_flag(monkeypatch, emails):
    emails["health_flag"] = [True, False, False]  # id 12 health (e.g. only by the LLM)
    fake = FakeRespond("Nové telo.")
    monkeypatch.setattr(ev, "respond", fake)
    ev.regenerate(table(row(33), row(12, category="order_cancellation")), emails, [33, 12], MODEL)
    assert fake.health == [False, True]


def test_ids_add_a_row_for_an_email_that_is_now_a_customer_reply(monkeypatch, emails):
    # id 68 was an agent message before (no row); now it is a customer reply -> a new row, sorted by id.
    monkeypatch.setattr(ev, "respond", FakeRespond("Nové telo."))
    evaluated = table(row(12, category="order_cancellation"), row(33, reviewer_ok="yes"), row(70))
    updated = ev.regenerate(evaluated, emails, [68], MODEL)
    assert list(updated["id"]) == [12, 33, 68, 70]  # inserted at its id position
    new = updated.set_index("id").loc[68]
    assert (new.generated_text, new.reviewer_ok, new.reviewer_note) == ("Nové telo.", "", "")
    assert updated.set_index("id").loc[33, "reviewer_ok"] == "yes"


def test_ids_without_a_row_that_stay_agent_messages_add_nothing(monkeypatch, emails):
    agent = BotResult(kind="agent_message", text="x", category="order_cancellation", reason="x")
    monkeypatch.setattr(ev, "respond", lambda *a, **k: agent)
    evaluated = table(row(33), row(12, category="order_cancellation"))
    assert ev.regenerate(evaluated, emails, [68], MODEL).equals(evaluated)


def test_main_ids_updates_the_csv_in_place(monkeypatch, tmp_path, emails):
    input_path, output_path = tmp_path / "emails_categorized.csv", tmp_path / "reply_eval.csv"
    emails.to_csv(input_path, index=False)
    table(row(33, generated_text="staré", reviewer_ok="no"), row(12, generated_text="nechať")).to_csv(
        output_path, index=False
    )
    monkeypatch.setattr(ev, "INPUT_PATH", input_path)
    monkeypatch.setattr(ev, "OUTPUT_PATH", output_path)
    monkeypatch.setattr(ev, "settings", Settings(LLM_BASE_URL="http://fake", LLM_MODEL=MODEL))
    monkeypatch.setattr(ev, "respond", FakeRespond("Nové telo."))
    monkeypatch.setattr(sys, "argv", ["evaluate_replies.py", "--ids", "33"])
    ev.main()

    saved = pd.read_csv(output_path, keep_default_na=False).set_index("id")
    assert (saved.loc[33, "generated_text"], saved.loc[33, "reviewer_ok"]) == ("Nové telo.", "no")
    assert saved.loc[12, "generated_text"] == "nechať"


@pytest.fixture
def full_run(monkeypatch, tmp_path, emails):
    """full_run(*args) -> runs main() on 3 emails with a fake respond(); every path in tmp_path."""
    input_path = tmp_path / "emails_categorized.csv"
    emails.to_csv(input_path, index=False)
    monkeypatch.setattr(ev, "INPUT_PATH", input_path)
    monkeypatch.setattr(ev, "OUTPUT_PATH", tmp_path / "reply_eval.csv")
    monkeypatch.setattr(ev, "NEW_OUTPUT_PATH", tmp_path / "reply_eval.new.csv")
    monkeypatch.setattr(ev, "settings", Settings(LLM_BASE_URL="http://fake", LLM_MODEL=MODEL))
    monkeypatch.setattr(ev, "respond", FakeRespond("Nové telo."))

    def run(*args: str) -> None:
        monkeypatch.setattr(sys, "argv", ["evaluate_replies.py", *args])
        ev.main()
    return run


def test_full_run_never_overwrites_the_reviewed_csv(full_run, capsys):
    ev.OUTPUT_PATH.write_text("reviewed", encoding="utf-8")
    full_run()
    assert ev.OUTPUT_PATH.read_text(encoding="utf-8") == "reviewed"
    assert len(pd.read_csv(ev.NEW_OUTPUT_PATH)) == 3
    assert str(ev.NEW_OUTPUT_PATH) in capsys.readouterr().out


def test_full_run_overwrites_only_with_the_flag(full_run):
    ev.OUTPUT_PATH.write_text("reviewed", encoding="utf-8")
    full_run("--overwrite")
    assert len(pd.read_csv(ev.OUTPUT_PATH)) == 3
    assert not ev.NEW_OUTPUT_PATH.exists()


def test_first_full_run_writes_the_csv(full_run):
    full_run()
    assert len(pd.read_csv(ev.OUTPUT_PATH)) == 3
    assert not ev.NEW_OUTPUT_PATH.exists()


def test_overwrite_only_for_a_full_run(full_run):
    with pytest.raises(SystemExit):
        full_run("--ids", "33", "--overwrite")


def test_eval_row_records_the_model_only_when_generation_ran():
    email = pd.DataFrame({"id": [68]}).itertuples().__next__()
    template_only = BotResult(kind="customer_reply", text="Ahoj,\n\nx\n\nTím zákazníckej podpory", body="x",
                              category="order_cancellation", reason="no order number", reply_source="template")
    assert ev.eval_row(email, "order_cancellation", "", template_only, MODEL)["model"] == ""
