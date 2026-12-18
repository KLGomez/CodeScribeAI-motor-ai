from pydantic import BaseModel, Field, SecretStr


class AnalyzeRequest(BaseModel):
    repoUrl: str
    githubToken: SecretStr = SecretStr("")
    userId: str
    jobId: str
    remainingMs: int | None = Field(default=None, gt=0)


class RevisionRequest(BaseModel):
    repoUrl: str
