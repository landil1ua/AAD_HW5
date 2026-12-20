"""Agentic RAG: база знань інвестора в ChromaDB (з ДЗ №2) і tool search_knowledge для агента researcher."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from config import CHROMA_DIR, KB_DIR, get_embeddings


def load_documents(kb_dir: Path = KB_DIR) -> list[Document]:
    """Один .md файл = один документ (одна тема, 2–5 речень)."""
    return [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
            for p in sorted(kb_dir.glob("*.md"))]


def get_vectorstore() -> Chroma:
    """Відкриває колекцію на диску; ембеддинги рахуємо лише якщо документів ще немає або їх кількість змінилась."""
    store = Chroma(collection_name="investor_knowledge", embedding_function=get_embeddings(),
                   persist_directory=str(CHROMA_DIR))
    docs = load_documents()
    if store._collection.count() != len(docs):
        # стабільні id (назва файлу): повторне додавання перезапише записи, а не створить дублі
        store.add_documents(docs, ids=[Path(d.metadata["source"]).stem for d in docs])
    return store


class SearchInput(BaseModel):
    query: str = Field(..., min_length=3, max_length=300, description="Питання або ключові слова природною мовою.")


def make_search_knowledge(retriever):
    """Створює tool поверх retriever'а (у тестах можна підставити фейковий)."""

    @tool(args_schema=SearchInput)
    def search_knowledge(query: str) -> str:
        """Пошук у базі знань інвестора: терміни, правила й принципи (P/E, диверсифікація, ETF,
        типи ордерів, волатильність, валютний ризик, дивіденди, податки).
        НЕ використовуй для цін акцій, показників конкретної компанії чи розрахунків."""
        docs = retriever.invoke(query)
        if not docs:
            return "Нічого не знайдено."
        return "\n---\n".join(f"[{d.metadata.get('source')}] {d.page_content}" for d in docs)

    return search_knowledge


def build_search_knowledge(k: int = 3):
    return make_search_knowledge(get_vectorstore().as_retriever(search_kwargs={"k": k}))
