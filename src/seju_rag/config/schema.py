from __future__ import annotations

from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    provider: str
    config: dict = Field(default_factory=dict)


class Mem0Config(BaseModel):
    llm: ProviderConfig
    embedder: ProviderConfig
    vector_store: ProviderConfig
    history_db_path: str = "./workspace/mem0/history.db"
    version: str = "v1.1"


class AppConfig(BaseModel):
    name: str = "seju-rag"
    env: str = "dev"


class RootConfig(BaseModel):
    app: AppConfig = AppConfig()
    mem0: Mem0Config
