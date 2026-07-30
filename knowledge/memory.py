from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import embeddings, llm
from schemas.memory import MemoryDecision


memory_store = Chroma(
    collection_name="travel_memory",
    embedding_function=embeddings,
    persist_directory="chroma_db/memory",
)


structured_llm = llm.with_structured_output(MemoryDecision)


def retrieve_memory(query: str, k: int = 3):
    return memory_store.similarity_search(query, k=k)


#decide whether to save in memory or not
def extract_memory(user_message: str) -> MemoryDecision:
    prompt = f"""
You are an AI memory manager.

Decide whether the following user message should be stored as long-term memory.

User Message:
{user_message}
"""

    return structured_llm.invoke(prompt)


def save_memory(memory: MemoryDecision):

    document = Document(
        page_content=memory.value,
        metadata={
            "category": memory.category,
            "key": memory.key,
        },
    )

    memory_store.add_documents([document])


def clear_memory():
    """Delete all stored memories from the vector store."""
    existing = memory_store.get()
    if existing and existing["ids"]:
        memory_store.delete(ids=existing["ids"])