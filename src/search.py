
import os

from dotenv import load_dotenv
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_postgres import PGVector
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.
- Quando encontrar a informação solicitada, responda de forma direta e completa.
- Preserve integralmente valores monetários, datas e nomes encontrados no CONTEXTO.

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA À PERGUNTA DO USUÁRIO.
"""


def format_documents(documents):
    """Concatena os documentos recuperados para formar o contexto."""

    return "\n\n".join(
        document.page_content
        for document in documents
    )


def search_prompt():
    """Cria a cadeia de busca semântica e geração de respostas."""

    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=os.getenv("GOOGLE_EMBEDDING_MODEL"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
        )

        vector_store = PGVector(
            embeddings=embeddings,
            connection=os.getenv("DATABASE_URL"),
            collection_name=os.getenv("PG_VECTOR_COLLECTION_NAME"),
            embedding_length=3072,
            use_jsonb=True,
        )

        retriever = vector_store.as_retriever(
            search_kwargs={"k": 10}
        )

        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GOOGLE_LLM_MODEL"),
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0,
            timeout=60,
            max_retries=2,
            transport="rest",
        )

        prompt = PromptTemplate(
            template=PROMPT_TEMPLATE,
            input_variables=["contexto", "pergunta"],
        )

        def retrieve_and_format(question):
            documents = retriever.invoke(question)

            if not documents:
                return ""

            return format_documents(documents)

        def prepare_input(question):
            contexto = retrieve_and_format(question)

            return {
                "contexto": contexto,
                "pergunta": question,
            }

        chain = (
            prepare_input
            | prompt
            | llm
            | StrOutputParser()
        )

        return chain

    except Exception as error:
        print(
            f"Erro ao inicializar a busca semântica: {error}"
        )

        return None
