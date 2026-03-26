from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re


class MemoryBackendError(RuntimeError):
    pass


@dataclass(slots=True)
class MemoryQueryResult:
    raw: Any


@dataclass(slots=True)
class MemoryRecallResult:
    raw: Any
    ranked: list[dict[str, Any]]


class SelfHostedMemoryService:
    """Thin wrapper around Mem0 OSS (`Memory`) for local/self-hosted usage."""

    def __init__(self, *, mem0_config: dict | None = None) -> None:
        self._memory = self._build_memory_client(mem0_config=mem0_config)

    @staticmethod
    def _build_memory_client(*, mem0_config: dict | None = None):
        try:
            from mem0 import Memory  # type: ignore
        except Exception as exc:
            raise MemoryBackendError(
                "Mem0 OSS import failed. Install dependency first: `uv sync`."
            ) from exc

        try:
            if mem0_config:
                return Memory.from_config(mem0_config)
            return Memory()
        except Exception as exc:
            raise MemoryBackendError(
                "Failed to initialize Mem0 self-hosted Memory(). Check local setup."
            ) from exc

    
    def add(self, *, user_id: str, text: str) -> Any:
        payload = (text or "").strip()
        if not payload:
            raise ValueError("text cannot be empty")
        return self._memory.add(payload, user_id=user_id)

    def search(self, *, user_id: str, query: str, limit: int = 5) -> MemoryQueryResult:
        prompt = (query or "").strip()
        if not prompt:
            raise ValueError("query cannot be empty")

        try:
            raw = self._memory.search(prompt, user_id=user_id, limit=max(1, int(limit)))
        except TypeError:
            # Keep compatibility with versions that do not support `limit`.
            raw = self._memory.search(prompt, user_id=user_id)
        return MemoryQueryResult(raw=raw)

    def check(self, *, user_id: str | None = None, memory_id: str | None = None) -> Any:
        if memory_id:
            return self._memory.get(memory_id)
        if not user_id:
            raise ValueError("user_id is required when memory_id is not provided")
        return self._memory.get_all(user_id=user_id)

    def delete(self, *, memory_id: str) -> Any:
        target = (memory_id or "").strip()
        if not target:
            raise ValueError("memory_id cannot be empty")
        return self._memory.delete(target)

    def delete_all(self, *, user_id: str) -> Any:
        target = (user_id or "").strip()
        if not target:
            raise ValueError("user_id cannot be empty")
        return self._memory.delete_all(user_id=target)

    def recall_with_rerank(
        self,
        *,
        user_id: str,
        query: str,
        top_k: int = 5,
        coarse_k: int = 20,
        use_model_rerank: bool = True,
    ) -> MemoryRecallResult:
        if use_model_rerank:
            try:
                coarse_raw = self._memory.search(
                    (query or "").strip(),
                    user_id=user_id,
                    limit=max(1, coarse_k),
                    rerank=True,
                )
                rows = self._extract_rows(coarse_raw)
                ranked = self._top_with_score_fallback(rows=rows, top_k=max(1, top_k))
                return MemoryRecallResult(raw=coarse_raw, ranked=ranked)
            except Exception:
                # Fall back to local rerank when provider/model reranking is unavailable.
                pass

        coarse = self.search(user_id=user_id, query=query, limit=max(1, coarse_k))
        rows = self._extract_rows(coarse.raw)
        ranked = self._rerank_rows(query=query, rows=rows, top_k=max(1, top_k))
        return MemoryRecallResult(raw=coarse.raw, ranked=ranked)

    @staticmethod
    def _top_with_score_fallback(*, rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if not rows:
            return []
        has_score = any(isinstance(r.get("score"), (int, float)) for r in rows)
        if not has_score:
            return rows[:top_k]
        ordered = sorted(rows, key=lambda r: float(r.get("score", 0.0)), reverse=True)
        return ordered[:top_k]

    @staticmethod
    def _extract_rows(raw: Any) -> list[dict[str, Any]]:
        if isinstance(raw, list):
            return [r for r in raw if isinstance(r, dict)]
        if isinstance(raw, dict):
            for key in ("results", "memories", "items", "data"):
                val = raw.get(key)
                if isinstance(val, list):
                    return [r for r in val if isinstance(r, dict)]
        return []

    @staticmethod
    def _extract_text(row: dict[str, Any]) -> str:
        for key in ("memory", "text", "content"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _extract_numeric_score(row: dict[str, Any]) -> float:
        value = row.get("score")
        if isinstance(value, (int, float)):
            return float(value)
        return 0.0

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        cleaned = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", " ", text or "").lower()
        return {t for t in cleaned.split() if t}

    def _rerank_rows(self, *, query: str, rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        q_tokens = self._tokenize(query)
        out: list[dict[str, Any]] = []
        for row in rows:
            text = self._extract_text(row)
            if not text:
                continue
            m_tokens = self._tokenize(text)
            lexical = (len(q_tokens & m_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            base = self._extract_numeric_score(row)
            # Normalize score to [0,1] conservatively across distance/similarity styles.
            base_norm = base if 0.0 <= base <= 1.0 else 1.0 / (1.0 + abs(base))
            rerank_score = 0.65 * lexical + 0.35 * base_norm
            out.append({**row, "rerank_score": round(rerank_score, 6)})

        out.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
        return out[:top_k]
