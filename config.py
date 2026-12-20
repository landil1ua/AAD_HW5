"""Налаштування: змінні оточення, LLM (OpenRouter), ембеддинги, шляхи до файлів."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
KB_DIR = ROOT / "knowledge_base"
CHROMA_DIR = ROOT / "chroma_db"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "agent_state.db"
MCP_SERVER_PATH = ROOT / "mcp_server.py"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# .env може лежати в папці ДЗ або на рівень вище (спільний для всіх ДЗ курсу)
load_dotenv(ROOT / ".env")
if not os.getenv("OPENROUTER_API_KEY"):
    load_dotenv(ROOT.parent / ".env")

OUTPUT_DIR.mkdir(exist_ok=True)

# Трейси ДЗ №3 — в окремий проєкт LangSmith (ключ і EU-endpoint беруться з .env)
os.environ["LANGSMITH_PROJECT"] = os.getenv("HW3_LANGSMITH_PROJECT", "hw3-mine")


def get_llm():
    """LLM для всіх агентів: DeepSeek через OpenAI-сумісний API OpenRouter."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "deepseek/deepseek-v4-flash"),
        base_url=OPENROUTER_BASE_URL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        temperature=0,
        timeout=60,
    )


def get_embeddings():
    """Ембеддинги для ChromaDB (bge-m3 через OpenRouter, як у ДЗ №2)."""
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "baai/bge-m3"),
        base_url=OPENROUTER_BASE_URL,
        api_key=os.getenv("OPENROUTER_API_KEY"),
        check_embedding_ctx_length=False,  # bge-m3 не розуміє токени OpenAI, шлемо звичайний текст
    )


def mcp_connection() -> dict:
    """Параметри запуску MCP-сервера для MultiServerMCPClient.

    Абсолютні шляхи до Python і до сервера: без них клієнт, запущений з іншої папки, сервер не знайде.
    """
    return {
        "investor": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(MCP_SERVER_PATH)],
        }
    }
