"""Pydantic schemas for LLM output."""

from typing import Literal

from pydantic import BaseModel, Field

from src.taxonomy import Category


class Classification(BaseModel):
    category: Category
    language: Literal["sk", "cs", "en", "de", "other"]
    reason: str = Field(max_length=250, description="Why this category, in English, max 20 words.")
