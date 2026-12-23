from typing import List

from pydantic import BaseModel, Field

from app.services.usage import ModelCall


class AnalyzeResponse(BaseModel):
    markdown: str
    tokensUsed: int
    calls: list[ModelCall] = Field(default_factory=list)
    commitSha: str | None = None
    durationMs: int
    sections: List[str]
    filesAnalyzed: int = 0
    filesTotal: int = 0
    truncated: bool = False
