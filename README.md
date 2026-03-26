# seju-rag

轻量级 `RAG + Mem0` 记忆层项目，用于给 agent 提供跨会话持久记忆与检索能力。

## 当前状态

- 仓库已初始化
- 已预置 Mem0 集成起步 Prompt
- 已预置 Python 项目骨架

## 快速开始

```bash
cd d:\ProjectsCollection\seju-rag
uv venv
uv sync
```

## Self-hosted Mem0

当前默认走 Mem0 开源版（self-hosted）路径。
配置文件为 `config.json`，支持 `${ENV_VAR}` 变量注入。

建议 `.env` 至少包含：

```dotenv
DEEPSEEK_API_KEY=
```

示例：

```bash
uv run seju-rag add --user-id user1 --text "I prefer dark mode and use VS Code."
uv run seju-rag search --user-id user1 --query "What editor do they use?" --limit 5
uv run seju-rag check --user-id user1
uv run seju-rag delete --memory-id <memory_id>
uv run seju-rag delete --all --user-id user1
uv run seju-rag recall --user-id user1 --query "editor" --coarse-k 20 --top-k 5
uv run seju-rag recall --user-id user1 --query "editor" --coarse-k 20 --top-k 5 --no-model-rerank
uv run seju-rag demo --user-id user1
```

指定配置文件：

```bash
uv run seju-rag --config config.json demo --user-id user1
```

## 目录结构

```text
seju-rag/
  src/seju_rag/
    __init__.py
    config/
      __init__.py
      loader.py
      schema.py
    main.py
    memory_service.py
  prompts/
    mem0_bootstrap_prompt.md
  .gitignore
  pyproject.toml
  README.md
```
