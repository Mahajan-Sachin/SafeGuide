from langchain_chroma import Chroma
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import os
import tempfile

from config import embeddings, llm


vector_store = Chroma(
    collection_name="travel_rag",
    embedding_function=embeddings,
    persist_directory="chroma_db/rag",
)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


def add_pdf(pdf_path: str):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    chunks = text_splitter.split_documents(documents)

    vector_store.add_documents(chunks)


def add_uploaded_pdf(uploaded_file):
    """Handle a Streamlit UploadedFile: save to temp, process, clean up."""

    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, uploaded_file.name)

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    add_pdf(temp_path)

    os.remove(temp_path)
    os.rmdir(temp_dir)


def add_text(text: str, source: str = "user_input"):
    """Index raw text into the RAG vector store (e.g., a govt SMS or advisory)."""

    from langchain_core.documents import Document

    doc = Document(page_content=text, metadata={"source": source})
    chunks = text_splitter.split_documents([doc])
    vector_store.add_documents(chunks)


retriever = MultiQueryRetriever.from_llm(
    retriever=vector_store.as_retriever(),
    llm=llm
)


def retrieve_documents(query: str):
    return retriever.invoke(query)

