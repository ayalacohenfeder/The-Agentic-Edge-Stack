"""Pydantic schemas for the FastAPI app and the Bonus-1 structured output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# /chat request and response
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000,
                         description="The user's message to the assistant.")
    stream: bool = Field(False, description="If true, use SSE streaming.")


class RetrievedChunkOut(BaseModel):
    score: float
    source: str
    chunk_id: int
    text: str


class ChatResponse(BaseModel):
    answer: str
    route: Literal["KNOWLEDGE", "DIRECT"]
    tool_called: bool
    retrieved: list[RetrievedChunkOut] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Bonus 1: Structured analysis schema
# ---------------------------------------------------------------------------
class TopicAnalysis(BaseModel):
    """Strict schema the model is asked to produce for the /analyze endpoint."""

    topics: list[str] = Field(
        ..., max_length=5,
        description="Up to 5 short topic tags extracted from the user's text.",
    )
    sentiment: Literal["positive", "neutral", "negative"]
    summary: str = Field(..., max_length=200,
                         description="One-sentence summary of the input.")
