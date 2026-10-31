"""CLI email chatbot: one email in, a customer reply or a message for a CC agent out.

Interactive: paste an email (several lines allowed), finish it with an empty line.
Type "exit" on its own line to quit.
"""

import argparse
import sys

from src.config import settings
from src.responder import BotResult, agent_line, respond

EXIT_WORD = "exit"


def format_result(result: BotResult, debug: bool = False) -> str:
    """debug adds reply_source and the validator's rejections (for the developer, not the CC agent)."""
    if result.kind == "agent_message":
        label = "[SPRÁVA PRE CC AGENTA]" if result.needs_human else "[SYSTÉMOVÁ SPRÁVA]"
        return f"{label} {result.text}" + _ai_note(result)
    out = f"[ODPOVEĎ PRE ZÁKAZNÍKA]\n{result.text}"
    if debug:
        out += f"\n\nreply_source: {result.reply_source}"
        if result.validator_reasons:
            out += f" (rejected: {', '.join(result.validator_reasons)})"
    if result.agent_note:
        note = agent_line(result.agent_note, result.category, result.order_numbers)
        out += f"\n\n[SPRÁVA PRE CC AGENTA] {note}" + _ai_note(result)
    return out


def _ai_note(result: BotResult) -> str:
    """The LLM classifier's reason under the agent line (output only)."""
    return f"\nAI note: {result.ai_note}" if result.ai_note else ""


def read_email() -> str | None:
    """Lines until an empty line. None on "exit" or end of input."""
    lines: list[str] = []
    while True:
        try:
            line = input("> " if not lines else "  ")
        except EOFError:
            return "\n".join(lines) if lines else None
        if not lines and line.strip().lower() == EXIT_WORD:
            return None
        if not line.strip():
            if lines:
                return "\n".join(lines)
            continue
        lines.append(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", help="answer one email and exit")
    parser.add_argument("--rules-only", action="store_true", help="do not use the LLM")
    parser.add_argument(
        "--no-generate", action="store_true", help="LLM classifies only; reply bodies are templates"
    )
    parser.add_argument("--debug", action="store_true", help="also print reply_source and rejected reasons")
    args = parser.parse_args()
    generate = not args.no_generate

    use_llm = settings.llm_enabled and not args.rules_only
    print(f"Mode: LLM ({settings.LLM_MODEL})" if use_llm else "Mode: rules-only")

    if args.text is not None:
        print(format_result(respond("", args.text, use_llm, generate), args.debug))
        return

    print('Paste an email, finish it with an empty line. "exit" quits.')
    while (email := read_email()) is not None:
        print(format_result(respond("", email, use_llm, generate), args.debug) + "\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Slovak diacritics in the Windows console
    main()
