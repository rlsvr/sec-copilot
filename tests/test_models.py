import pytest
from pydantic import ValidationError

from app.models import AskRequest


def test_ask_request_normalizes_ticker_and_question():
    request = AskRequest(question="  What changed?  ", ticker=" nvda ")
    assert request.question == "What changed?"
    assert request.ticker == "NVDA"


@pytest.mark.parametrize("ticker", ["   ", "NVDA!"])
def test_ask_request_rejects_invalid_ticker(ticker):
    with pytest.raises(ValidationError):
        AskRequest(question="Question", ticker=ticker)


def test_ask_request_rejects_blank_question():
    with pytest.raises(ValidationError):
        AskRequest(question="   ")
