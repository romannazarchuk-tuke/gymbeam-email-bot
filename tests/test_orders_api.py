import pytest
import requests

from src import orders_api
from src.config import Settings
from src.orders_api import STATUS_SK, cancel_order
from src.responder import respond

API_URL = "https://orders.example/exec"
API_KEY = "test-secret-key"

# Response bodies exactly as documented in the assignment PDF (Príloha 1).
SUCCESS = {
    "status": "success",
    "order_number": "45892",
    "previous_status": "processing",
    "cancelled_at": "2024-11-15T10:30:00.000Z",
    "refund_amount": 45.99,
    "message": "Objednávka bola úspešne zrušená",
}
NOT_CANCELLABLE = {
    "status": "error",
    "error_code": "ORDER_NOT_CANCELLABLE",
    "message": "Objednávku nie je možné zrušiť. Aktuálny stav: sent",
    "current_status": "sent",
}
NOT_FOUND = {
    "status": "error",
    "error_code": "ORDER_NOT_FOUND",
    "message": "Objednávka 99999 neexistuje",
}
MISSING_ORDER_NUMBER = {
    "status": "error",
    "error_code": "MISSING_ORDER_NUMBER",
    "message": "Číslo objednávky chýba",
}
UNAUTHORIZED = {
    "status": "error",
    "error_code": "UNAUTHORIZED",
    "message": "Neplatný API kľúč",
}


class FakeResponse:
    def __init__(self, status_code: int, body=None, json_error: bool = False):
        self.status_code = status_code
        self._body = body
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise requests.JSONDecodeError("Expecting value", "<html>", 0)
        return self._body


def test_real_requests_are_blocked_in_tests():
    # conftest: a configured URL alone must never lead to a real request
    with pytest.raises(RuntimeError, match="network call in a test"):
        requests.post("https://example.com")


@pytest.fixture
def api(monkeypatch):
    """Configures the API and replaces requests.post. Set api.response or api.exception."""

    class Api:
        calls: list = []
        response = None
        exception = None

    def fake_post(url, **kwargs):
        Api.calls.append((url, kwargs))
        if Api.exception is not None:
            raise Api.exception
        return Api.response

    Api.calls = []
    monkeypatch.setattr(orders_api, "settings", Settings(ORDERS_API_URL=API_URL, ORDERS_API_KEY=API_KEY))
    monkeypatch.setattr(orders_api.requests, "post", fake_post)
    return Api


def test_success(api):
    # The documented code for success is 200 as well, so one case covers both.
    api.response = FakeResponse(200, SUCCESS)
    result = cancel_order("45892")
    assert result.outcome == "cancelled"
    assert result.refund_amount == 45.99
    assert result.previous_status == "processing"
    assert result.current_status is None
    assert result.message == "Objednávka bola úspešne zrušená"


@pytest.mark.parametrize("refund", ["45.99", True, None, [45.99]], ids=["string", "bool", "null", "list"])
def test_success_with_non_number_refund_has_no_amount(api, refund):
    api.response = FakeResponse(200, {**SUCCESS, "refund_amount": refund})
    result = cancel_order("45892")
    assert result.outcome == "cancelled"
    assert result.refund_amount is None


@pytest.mark.parametrize("previous", [None, 7, ["processing"]], ids=["null", "number", "list"])
def test_success_with_non_string_previous_status(api, previous):
    api.response = FakeResponse(200, {**SUCCESS, "previous_status": previous})
    result = cancel_order("45892")
    assert result.outcome == "cancelled"
    assert result.previous_status is None


def test_success_without_refund_field_has_no_amount(api):
    api.response = FakeResponse(200, {k: v for k, v in SUCCESS.items() if k != "refund_amount"})
    result = cancel_order("45892")
    assert result.outcome == "cancelled"
    assert result.refund_amount is None


def test_request_format(api):
    api.response = FakeResponse(200, SUCCESS)
    cancel_order("45892")
    assert len(api.calls) == 1
    url, kwargs = api.calls[0]
    assert url == API_URL
    assert kwargs["params"] == {"api_key": API_KEY}
    assert kwargs["json"] == {"order_number": "45892"}  # a string, not an int
    assert kwargs["timeout"] == 10
    assert kwargs["allow_redirects"] is True


@pytest.mark.parametrize("http_code", [200, 400], ids=["observed_200", "documented_400"])
def test_not_cancellable(api, http_code):
    api.response = FakeResponse(http_code, NOT_CANCELLABLE)
    result = cancel_order("63478")
    assert result.outcome == "not_cancellable"
    assert result.current_status == "sent"
    assert result.refund_amount is None
    assert result.message == "Objednávku nie je možné zrušiť. Aktuálny stav: sent"


def test_pending_payment_not_cancellable_is_escalated(api):
    # Observed on the live mock (2026-10-30): 69743 is listed in the PDF as a successful cancellation
    # and pending_payment as cancellable, yet the mock answers ORDER_NOT_CANCELLABLE.
    api.response = FakeResponse(200, {
        "status": "error",
        "error_code": "ORDER_NOT_CANCELLABLE",
        "message": "Objednávku nie je možné zrušiť. Aktuálny stav: pending_payment",
        "current_status": "pending_payment",
    })
    result = cancel_order("69743")
    assert result.outcome == "not_cancellable"
    assert result.current_status == "pending_payment"

    reply = respond("Zrušenie", "Prosím, zrušte objednávku 69743.", use_llm=False)
    assert reply.kind == "agent_message"
    assert reply.reason == "not cancellable, unexpected status 'pending_payment'"


@pytest.mark.parametrize("http_code", [200, 404], ids=["observed_200", "documented_404"])
def test_not_found(api, http_code):
    api.response = FakeResponse(http_code, NOT_FOUND)
    result = cancel_order("99999")
    assert result.outcome == "not_found"
    assert result.message == "Objednávka 99999 neexistuje"


@pytest.mark.parametrize("http_code", [200, 400], ids=["observed_200", "documented_400"])
def test_missing_order_number(api, http_code):
    api.response = FakeResponse(http_code, MISSING_ORDER_NUMBER)
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_missing_order_number"


@pytest.mark.parametrize("http_code", [200, 401], ids=["observed_200", "documented_401"])
def test_unauthorized(api, http_code):
    api.response = FakeResponse(http_code, UNAUTHORIZED)
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_unauthorized"


def test_timeout_is_error_and_not_retried(api):
    api.exception = requests.Timeout()
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_timeout"
    assert len(api.calls) == 1


def test_api_key_never_leaks_from_failing_request(api):
    # requests puts the full URL, query string included, into its exception messages.
    api.exception = requests.ConnectionError(f"Max retries exceeded with url: /exec?api_key={API_KEY}")
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_request_failed"
    dumped = repr(result) + str(result.model_dump())
    assert API_KEY not in dumped
    assert "api_key" not in dumped
    assert API_URL not in dumped


def test_non_json_body(api):
    api.response = FakeResponse(200, json_error=True)
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_unexpected_body"


@pytest.mark.parametrize("body", [[], "ok", {}, {"status": "weird"}, {"status": "error", "error_code": "NEW"}])
def test_unexpected_body(api, body):
    api.response = FakeResponse(200, body)
    assert cancel_order("45892").message == "orders_api_unexpected_body"


def test_server_error(api):
    api.response = FakeResponse(500, SUCCESS)
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_server_error"


def test_success_with_numeric_order_number(api):
    api.response = FakeResponse(200, {**SUCCESS, "order_number": 45892})
    assert cancel_order("45892").outcome == "cancelled"


def test_success_for_another_order_is_not_trusted(api):
    api.response = FakeResponse(200, SUCCESS)  # body says 45892
    result = cancel_order("67234")
    assert result.outcome == "error"
    assert result.message == "orders_api_unexpected_body"


def test_not_configured_makes_no_request(api, monkeypatch):
    monkeypatch.setattr(orders_api, "settings", Settings())
    result = cancel_order("45892")
    assert result.outcome == "error"
    assert result.message == "orders_api_not_configured"
    assert api.calls == []


@pytest.mark.parametrize("number", ["4589", "458920", "45a92", "", " 45892", "45892\n"])
def test_invalid_order_number_makes_no_request(api, number):
    result = cancel_order(number)
    assert result.outcome == "error"
    assert result.message == "invalid_order_number"
    assert api.calls == []


def test_status_table():
    assert {name for name, info in STATUS_SK.items() if info.cancellable} == {
        "processing",
        "in_transit",
        "pending_payment",
    }
    assert {name for name, info in STATUS_SK.items() if not info.cancellable} == {
        "sent",
        "delivered",
        "received",
    }
    assert STATUS_SK["processing"].text_sk == "Objednávka sa spracováva"
    assert STATUS_SK["received"].text_sk == "Objednávka bola prevzatá"
