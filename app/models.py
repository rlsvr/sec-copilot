from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    ticker: str | None = Field(default=None, max_length=10)

    @field_validator("ticker")
    @classmethod
    def normalize_ticker(cls, value: str | None) -> str | None:
        value = value.strip().upper() if value else value
        if value == "":
            raise ValueError("Ticker must not be blank")
        if value and not all(char.isalnum() or char in ".-" for char in value):
            raise ValueError("Ticker contains invalid characters")
        return value

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be blank")
        return value


class Source(BaseModel):
    document_id: str
    ticker: str
    filing_type: str
    period: str
    section: str
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
