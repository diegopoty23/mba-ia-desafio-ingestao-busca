
import os
import sys
import time
import hashlib

from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

BATCH_SIZE = 5
BATCH_INTERVAL = 25
MAX_RETRIES = 5


def generate_chunk_id(pdf_name, chunk, index):
    """Gera um identificador determinístico para cada chunk."""

    content = (
        f"{pdf_name}|"
        f"{chunk.metadata.get('page', 0)}|"
        f"{index}|"
        f"{chunk.page_content}"
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def generate_embeddings_with_retry(embeddings, texts):
    """Gera embeddings com novas tentativas para erros temporários."""

    for attempt in range(MAX_RETRIES):
        try:
            return embeddings.embed_documents(
                texts,
                batch_size=len(texts),
            )

        except Exception as error:
            message = str(error)

            temporary_error = (
                "429" in message
                or "503" in message
                or "RESOURCE_EXHAUSTED" in message
                or "UNAVAILABLE" in message
            )

            if not temporary_error or attempt == MAX_RETRIES - 1:
                raise

            wait_time = min(25 * (2 ** attempt), 120)

            print(
                f"API temporariamente indisponível. "
                f"Tentativa {attempt + 1}/{MAX_RETRIES}. "
                f"Aguardando {wait_time} segundos..."
            )

            time.sleep(wait_time)


def ingest_pdf():
    """Processa o PDF e armazena seus embeddings no PostgreSQL."""

    pdf_path = os.getenv("PDF_PATH")
    database_url = os.getenv("DATABASE_URL")
    collection_name = os.getenv("PG_VECTOR_COLLECTION_NAME")
    embedding_model = os.getenv("GOOGLE_EMBEDDING_MODEL")
    google_api_key = os.getenv("GOOGLE_API_KEY")

    required = {
        "PDF_PATH": pdf_path,
        "DATABASE_URL": database_url,
        "PG_VECTOR_COLLECTION_NAME": collection_name,
        "GOOGLE_EMBEDDING_MODEL": embedding_model,
        "GOOGLE_API_KEY": google_api_key,
    }

    missing = [
        name for name, value in required.items()
        if not value
    ]

    if missing:
        raise ValueError(
            f"Configurações ausentes no .env: {', '.join(missing)}"
        )

    project_root = Path(__file__).resolve().parent.parent
    pdf_file = Path(pdf_path)

    if not pdf_file.is_absolute():
        pdf_file = project_root / pdf_file

    if not pdf_file.exists():
        raise FileNotFoundError(
            f"Arquivo PDF não encontrado: {pdf_file}"
        )

    print(f"PDF encontrado: {pdf_file}")
    print("Carregando documento...")

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    if not documents:
        raise ValueError("O PDF não contém páginas.")

    print(f"Páginas carregadas: {len(documents)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    chunks = [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise ValueError(
            "Nenhum conteúdo textual foi extraído do PDF."
        )

    print(f"Chunks gerados: {len(chunks)}")
    print(f"Modelo de embeddings: {embedding_model}")

    embeddings = GoogleGenerativeAIEmbeddings(
        model=embedding_model,
        google_api_key=google_api_key,
    )

    # Inicializa a coleção e substitui somente a coleção deste projeto.
    print(f"Preparando coleção: {collection_name}")

    vector_store = PGVector(
        embeddings=embeddings,
        connection=database_url,
        collection_name=collection_name,
        embedding_length=3072,
        pre_delete_collection=True,
        use_jsonb=True,
    )

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):
        batch = chunks[start:start + BATCH_SIZE]

        batch_number = (start // BATCH_SIZE) + 1
        total_batches = (
            total_chunks + BATCH_SIZE - 1
        ) // BATCH_SIZE

        texts = [
            chunk.page_content
            for chunk in batch
        ]

        metadatas = [
            chunk.metadata
            for chunk in batch
        ]

        ids = [
            generate_chunk_id(pdf_file.name, chunk, start + index)
            for index, chunk in enumerate(batch)
        ]

        print(
            f"\nProcessando lote {batch_number}/{total_batches} "
            f"({len(batch)} chunks)..."
        )

        vectors = generate_embeddings_with_retry(
            embeddings,
            texts,
        )

        vector_store.add_embeddings(
            texts=texts,
            embeddings=vectors,
            metadatas=metadatas,
            ids=ids,
        )

        print(
            f"Lote {batch_number}/{total_batches} "
            f"armazenado com sucesso."
        )

        if start + BATCH_SIZE < total_chunks:
            print(
                f"Aguardando {BATCH_INTERVAL} segundos "
                "para respeitar a cota da API..."
            )
            time.sleep(BATCH_INTERVAL)

    print("\n===================================")
    print("INGESTÃO CONCLUÍDA COM SUCESSO!")
    print("===================================")
    print(f"PDF: {pdf_file.name}")
    print(f"Páginas: {len(documents)}")
    print(f"Chunks armazenados: {total_chunks}")
    print(f"Coleção: {collection_name}")


if __name__ == "__main__":
    try:
        ingest_pdf()

    except Exception as error:
        print(f"\nERRO NA INGESTÃO: {error}")
        sys.exit(1)
