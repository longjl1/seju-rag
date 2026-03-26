from __future__ import annotations

import argparse
import json
from typing import Any

from dotenv import load_dotenv

from seju_rag.config import load_config
from seju_rag.memory_service import MemoryBackendError, SelfHostedMemoryService


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="seju-rag self-hosted Mem0 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    add_cmd = sub.add_parser("add", help="Add memory for a user")
    add_cmd.add_argument("--user-id", required=True)
    add_cmd.add_argument("--text", required=True)

    search_cmd = sub.add_parser("search", help="Search memory for a user")
    search_cmd.add_argument("--user-id", required=True)
    search_cmd.add_argument("--query", required=True)
    search_cmd.add_argument("--limit", type=int, default=5)

    check_cmd = sub.add_parser("check", help="Check one memory or list all memories")
    check_cmd.add_argument("--user-id")
    check_cmd.add_argument("--memory-id")

    delete_cmd = sub.add_parser("delete", help="Delete one memory or delete all by user")
    delete_cmd.add_argument("--memory-id")
    delete_cmd.add_argument("--user-id")
    delete_cmd.add_argument("--all", action="store_true")

    recall_cmd = sub.add_parser("recall", help="Retrieve + rerank memories")
    recall_cmd.add_argument("--user-id", required=True)
    recall_cmd.add_argument("--query", required=True)
    recall_cmd.add_argument("--top-k", type=int, default=5)
    recall_cmd.add_argument("--coarse-k", type=int, default=20)
    recall_cmd.add_argument(
        "--no-model-rerank",
        action="store_true",
        help="Disable Mem0 model rerank and force local fallback rerank",
    )

    demo_cmd = sub.add_parser("demo", help="Run a quick local self-hosted demo")
    demo_cmd.add_argument("--user-id", default="user1")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    return parser


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def main() -> None:
    load_dotenv()
    parser = _build_parser()
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
        memory = SelfHostedMemoryService(
            mem0_config=cfg.mem0.model_dump(exclude_none=True),
        )
    except MemoryBackendError as exc:
        print(f"[error] {exc}")
        return
    except Exception as exc:
        print(f"[error] Invalid config or env setup: {exc}")
        return

    if args.command == "add":
        result = memory.add(user_id=args.user_id, text=args.text)
        _print_json({"status": "ok", "result": result})
        return

    if args.command == "search":
        result = memory.search(user_id=args.user_id, query=args.query, limit=args.limit)
        _print_json({"status": "ok", "result": result.raw})
        return

    if args.command == "check":
        if not args.memory_id and not args.user_id:
            print("[error] check requires --memory-id or --user-id")
            return
        result = memory.check(user_id=args.user_id, memory_id=args.memory_id)
        _print_json({"status": "ok", "result": result})
        return

    if args.command == "delete":
        if args.memory_id:
            result = memory.delete(memory_id=args.memory_id)
            _print_json({"status": "ok", "scope": "single", "result": result})
            return
        if args.all and args.user_id:
            result = memory.delete_all(user_id=args.user_id)
            _print_json({"status": "ok", "scope": "all_by_user", "result": result})
            return
        print("[error] delete requires --memory-id or (--all --user-id)")
        return

    if args.command == "recall":
        result = memory.recall_with_rerank(
            user_id=args.user_id,
            query=args.query,
            top_k=args.top_k,
            coarse_k=args.coarse_k,
            use_model_rerank=not args.no_model_rerank,
        )
        _print_json({"status": "ok", "ranked": result.ranked, "coarse_raw": result.raw})
        return

    if args.command == "demo":
        seed = "I prefer dark mode and use VS Code."
        memory.add(user_id=args.user_id, text=seed)
        result = memory.recall_with_rerank(
            user_id=args.user_id,
            query="What editor does this user use?",
            top_k=5,
            coarse_k=20,
        )
        _print_json(
            {
                "status": "ok",
                "seed_memory": seed,
                "search_query": "What editor does this user use?",
                "ranked": result.ranked,
                "coarse_raw": result.raw,
            }
        )
        return


if __name__ == "__main__":
    main()
