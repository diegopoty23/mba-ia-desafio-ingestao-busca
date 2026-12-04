# Ingestão e Busca Semântica com LangChain e PostgreSQL

Projeto desenvolvido como desafio do MBA em Engenharia de Software com Inteligência Artificial. A aplicação realiza a ingestão de documentos PDF, armazena seus embeddings em um banco PostgreSQL com pgVector e permite consultas em linguagem natural por meio de uma interface CLI.

## Tecnologias utilizadas

- Python 3.12
- LangChain
- PostgreSQL 17
- pgVector
- Docker e Docker Compose
- Google Gemini para embeddings e geração de respostas.

## Modelos de IA

- **Embeddings:** `gemini-embedding-001`
- **LLM:** `gemini-3.5-flash-lite`

## Estrutura do projeto

```text
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── .gitignore
├── document.pdf
├── README.md
└── src/
    ├── ingest.py
    ├── search.py
    └── chat.py
```

## Pré-requisitos

- Python 3.12 ou superior.
- Docker Desktop com Docker Compose.
- Chave de API do Google Gemini.

A chave pode ser criada no [Google AI Studio](https://aistudio.google.com/apikey).

## Configuração do ambiente

Clone o repositório:

```bash
git clone https://github.com/diegopoty23/mba-ia-desafio-ingestao-busca.git
cd mba-ia-desafio-ingestao-busca
```

### 1. Criar e ativar o ambiente virtual

**Windows (Git Bash):**

```bash
py -3.12 -m venv venv
source venv/Scripts/activate
```

**Windows (CMD):**

```cmd
py -3.12 -m venv venv
venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3.12 -m venv venv
source venv/bin/activate
```

Após ativar o ambiente virtual, confirme a versão do Python:

```bash
python --version
```

O resultado esperado é Python 3.12.x ou superior.

### 2. Atualizar o pip

```bash
python -m pip install --upgrade pip
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 4. Configurar as variáveis de ambiente

Crie o arquivo `.env` a partir do modelo:

**Windows (CMD):**

```cmd
copy .env.example .env
```

**Linux/macOS ou Git Bash:**

```bash
cp .env.example .env
```

Configure a chave da API do Google no arquivo `.env`:

```env
GOOGLE_API_KEY=sua_chave_google
GOOGLE_EMBEDDING_MODEL=gemini-embedding-001
GOOGLE_LLM_MODEL=gemini-3.5-flash-lite

DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:55433/rag
PG_VECTOR_COLLECTION_NAME=documentos_pdf
PDF_PATH=document.pdf
```

**Importante:** nunca compartilhe ou envie o arquivo `.env` para o GitHub, pois ele contém sua chave de API.

## Execução

### 1. Iniciar o banco de dados

```bash
docker compose up -d
```

### 2. Realizar a ingestão do PDF

```bash
python src/ingest.py
```

O processo realiza a leitura do PDF, divide o conteúdo em chunks de 1000 caracteres com overlap de 150, gera os embeddings e armazena os vetores no PostgreSQL com pgVector.

### 3. Iniciar o chat

```bash
python src/chat.py
```

Digite suas perguntas no terminal. Para encerrar a aplicação, digite:

```text
sair
```

## Funcionamento da busca

A cada pergunta, a aplicação:

1. Converte a pergunta em embedding.
2. Recupera os 10 documentos mais relevantes no banco vetorial (`k=10`).
3. Concatena os trechos recuperados e monta o contexto.
4. Envia o contexto e a pergunta para o modelo Gemini.
5. Retorna a resposta no terminal.

As respostas são restritas ao conteúdo recuperado do PDF. Quando não há informações suficientes no contexto, a aplicação utiliza a resposta:

```text
Não tenho informações necessárias para responder sua pergunta.
```

## Observação sobre embeddings

O modelo `gemini-embedding-001` gera vetores com dimensão 3072, configuração utilizada na aplicação.

Caso o modelo de embeddings seja alterado, a dimensão configurada e a collection vetorial deverão ser compatibilizadas. A ingestão do projeto recria a collection antes de inserir os documentos.

## Autor

Diego Lopes