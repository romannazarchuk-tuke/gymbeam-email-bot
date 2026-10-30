"""Client for the mock order-cancellation API from the assignment (Príloha 1).

The live endpoint answers every request with HTTP 200 (after a 302 redirect), errors included,
so the outcome is decided from the JSON body only. Error messages are fixed codes: requests
exceptions contain the full URL with ?api_key=..., so they are never forwarded.
"""

import re
import sys
from typing import Literal, NamedTuple

import requests
from pydantic import BaseModel

from src.config import settings

TIMEOUT_SECONDS = 10
_ORDER_NUMBER_RE = re.compile(r"\d{5}")


class StatusInfo(NamedTuple):
    text_sk: str
    cancellable: bool


STATUS_SK: dict[str, StatusInfo] = {
    "processing": StatusInfo("Objednávka sa spracováva", True),
    "in_transit": StatusInfo("Objednávka je v preprave", True),
    "pending_payment": StatusInfo("Čaká sa na platbu", True),
    "sent": StatusInfo("Objednávka bola odoslaná", False),
    "delivered": StatusInfo("Objednávka bola doručená", False),
    "received": StatusInfo("Objednávka bola prevzatá", False),
}


class CancelResult(BaseModel):
    outcome: Literal["cancelled", "not_cancellable", "not_found", "error"]
    current_status: str | None = None
    previous_status: str | None = None  # success only: the status before the cancellation
    refund_amount: float | None = None
    message: str


def _error(message: str) -> CancelResult:
    return CancelResult(outcome="error", message=message)


def cancel_order(order_number: str) -> CancelResult:
    """Cancel one order. Never raises; anything unexpected becomes outcome "error"."""
    if not settings.orders_api_enabled:
        return _error("orders_api_not_configured")
    if not isinstance(order_number, str) or not _ORDER_NUMBER_RE.fullmatch(order_number):
        return _error("invalid_order_number")

    # No retry: cancellation is not idempotent in a real system. After a timeout we don't know
    # whether it happened, so we report an error and the bot escalates to a CC agent.
    try:
        response = requests.post(
            settings.ORDERS_API_URL,
            params={"api_key": settings.ORDERS_API_KEY},
            json={"order_number": order_number},
            timeout=TIMEOUT_SECONDS,
            allow_redirects=True,  # Apps Script answers with a 302 redirect
        )
    except requests.Timeout:
        return _error("orders_api_timeout")
    except requests.RequestException:
        return _error("orders_api_request_failed")

    if response.status_code == 401:
        return _error("orders_api_unauthorized")
    if response.status_code >= 500:
        return _error("orders_api_server_error")
    try:
        body = response.json()
    except ValueError:
        return _error("orders_api_unexpected_body")
    if not isinstance(body, dict):
        return _error("orders_api_unexpected_body")
    return _parse_body(body, order_number)


def _parse_body(body: dict, order_number: str) -> CancelResult:
    status = body.get("status")
    error_code = body.get("error_code")
    message = body.get("message")
    if not isinstance(message, str):
        message = ""

    if status == "success":
        # Only report a cancellation when the API confirms it for THIS order.
        # str(): a numeric order_number in the response still matches.
        if str(body.get("order_number")) != order_number:
            return _error("orders_api_unexpected_body")
        refund = body.get("refund_amount")
        is_number = isinstance(refund, (int, float)) and not isinstance(refund, bool)
        previous = body.get("previous_status")
        return CancelResult(
            outcome="cancelled",
            previous_status=previous if isinstance(previous, str) else None,
            refund_amount=refund if is_number else None,
            message=message,
        )
    if status != "error":
        return _error("orders_api_unexpected_body")
    if error_code == "ORDER_NOT_CANCELLABLE":
        current = body.get("current_status")
        return CancelResult(
            outcome="not_cancellable",
            current_status=current if isinstance(current, str) else None,
            message=message,
        )
    if error_code == "ORDER_NOT_FOUND":
        return CancelResult(outcome="not_found", message=message)
    if error_code == "UNAUTHORIZED":
        return _error("orders_api_unauthorized")
    if error_code == "MISSING_ORDER_NUMBER":
        return _error("orders_api_missing_order_number")
    return _error("orders_api_unexpected_body")


if __name__ == "__main__":
    print(repr(cancel_order(sys.argv[1])))
