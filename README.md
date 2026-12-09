# PageRAG

PageRAG is a document question-answering application with a FastAPI API
and an evaluation pipeline for systematically comparing retrieval
strategies and generation models.

Upload PDF or DOCX documents, ask questions, and receive answers
grounded in the retrieved document context, along with source
information. The project supports three retrieval modes and includes a
repeatable generation and RAGAS evaluation workflow for measuring
retrieval and answer quality.

## Features

-   PDF and DOCX document ingestion.
-   Word-based text chunking and local sentence-transformer embeddings.
-   Persistent Chroma vector storage.
-   BM25 keyword retrieval and Reciprocal Rank Fusion (RRF).
-   Optional cross-encoder reranking.
-   Multiple LLM providers through configurable clients.
-   Streaming and non-streaming question answering.
-   Experiment generation across models and retrieval modes.
-   RAGAS evaluation with resumable evaluation and failed-record
    recovery.
-   Experiment reports with metric aggregations and charts.

## Retrieval strategies

PageRAG supports three retrieval modes:

  -----------------------------------------------------------------------
  Mode                                Retrieval process
  ----------------------------------- -----------------------------------
  `vector_only`                       Dense vector similarity search for
                                      semantically related chunks.

  `hybrid`                            Vector search and BM25 keyword
                                      search, combined using Reciprocal
                                      Rank Fusion (RRF).

  `hybrid_rerank`                     Hybrid retrieval followed by
                                      cross-encoder reranking; the
                                      highest-ranked chunks are passed to
                                      the generation model.
  -----------------------------------------------------------------------

The intended benefit of hybrid retrieval is to combine semantic matching
with exact-term matching. Reranking then provides another
relevance-ordering step over the candidate chunks. The evaluation
pipeline is used to measure whether these strategies help on the
project's question set rather than assuming one mode is always best.

If the retrieved context does not contain enough information to answer a
question, the generation prompt instructs the model to acknowledge the
limitation rather than invent an answer.

## How it works

### Document ingestion

``` text
PDF / DOCX
    |
    v
Text extraction
    |
    v
Chunking
    |
    v
Embedding
    |
    +--------------------> Chroma persistent vector collection
    |
    +--------------------> BM25 index (in memory)
```

### Query and generation

``` text
User question
    |
    +--------------------> Vector search
    |
    +--------------------> BM25 search
                              |
                              v
                       RRF fusion (hybrid modes)
                              |
                              v
                    Cross-encoder reranking
                    (hybrid_rerank only)
                              |
                              v
                    Select top_k chunks
                              |
                              v
                       Generation LLM
                              |
                              v
                    Answer and source details
```

### Core retrieval components

-   **Extraction:** `pypdf` and `python-docx` extract text from PDF and
    DOCX files. Extraction work is kept off the asynchronous event loop.
-   **Chunking:** Text is split into word-based chunks of 165 words with
    33 words of overlap. Chunk IDs follow the `{filename}_chunk_{n}`
    convention.
-   **Embeddings:** `all-MiniLM-L6-v2` creates 384-dimensional
    embeddings locally.
-   **Vector store:** Chroma uses a persistent client and cosine
    distance; the default storage directory is `./doc_db`.
-   **Keyword retrieval:** `rank-bm25` with `BM25Okapi` provides
    keyword-based retrieval. The tokenizer lowercases text and strips
    edge punctuation. The BM25 index is held in memory and rebuilt after
    document changes.
-   **Fusion:** Reciprocal Rank Fusion (RRF), with `k = 60`, combines
    ranked results by chunk ID without directly comparing scores from
    different retrieval systems.
-   **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores
    query/chunk pairs and reorders hybrid candidates.
-   **Generation:** Configurable LLM clients support the configured
    providers. Ollama is accessed through its OpenAI-compatible API;
    Gemini uses its OpenAI-compatible endpoint.

## API

Interactive API documentation is available at `/docs` while the FastAPI
server is running.

  -------------------------------------------------------------------------
  Method                  Path                      Description
  ----------------------- ------------------------- -----------------------
  `GET`                   `/`                       List available
                                                    endpoints.

  `POST`                  `/documents/upload`       Upload a PDF or DOCX
                                                    document. Uploading a
                                                    file with the same name
                                                    replaces its existing
                                                    chunks.

  `GET`                   `/documents/`             List uploaded
                                                    documents. Supports
                                                    pagination parameters
                                                    such as `skip` and
                                                    `limit`.

  `DELETE`                `/documents/{doc_name}`   Delete a document and
                                                    its chunks.

  `POST`                  `/query/`                 Ask a question and
                                                    receive an answer with
                                                    source information.

  `POST`                  `/query/stream`           Stream an answer using
                                                    server-sent events.

  `POST`                  `/query/chunks`           Inspect retrieved
                                                    chunks without invoking
                                                    the generation LLM.
  -------------------------------------------------------------------------

### Query request

The query endpoint accepts a request similar to:

``` json
{
  "query": "How many layers are in the encoder stack?",
  "provider": "ollama",
  "model": "qwen3:14b",
  "mode": "hybrid_rerank",
  "fetch_k": 20,
  "top_k": 8,
  "token_limit": 2000
}
```

  -----------------------------------------------------------------------
  Field                               Description
  ----------------------------------- -----------------------------------
  `query`                             User question; must contain at
                                      least 5 characters.

  `provider`                          Configured generation provider,
                                      such as `ollama`, `gemini`, or
                                      `openai`.

  `model`                             Model identifier understood by the
                                      selected provider.

  `mode`                              `vector_only`, `hybrid`, or
                                      `hybrid_rerank`.

  `fetch_k`                           Number of candidates requested from
                                      each retrieval strategy.

  `top_k`                             Number of final chunks passed to
                                      the generation model.

  `token_limit`                       Maximum generation output-token
                                      limit.
  -----------------------------------------------------------------------

The exact defaults are defined by the application's request schema and
configuration.

### Example requests

Upload a document:

``` bash
curl -F "file=@Attention.pdf" http://127.0.0.1:8000/documents/upload
```

Ask a question:

``` bash
curl -X POST http://127.0.0.1:8000/query/ \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the feed-forward inner-layer dimension?",
    "provider": "ollama",
    "model": "qwen3:14b",
    "mode": "hybrid_rerank"
  }'
```

A response contains the generated answer, source information, and the
original question. The precise response schema is defined in the
application's Pydantic response model.

Query endpoints are rate limited to 10 requests per minute per client.

## Evaluation pipeline

PageRAG includes an evaluation workflow that generates answers for a
question set under multiple model and retrieval-mode combinations, then
evaluates the saved generations with RAGAS.

The evaluation pipeline is separate from the live FastAPI request
lifecycle. It uses explicit application resources, allowing experiments
to run from Python without requiring the API server to be running.

### Experiment design

The current evaluation dataset contains 30 questions divided into three
categories:

  ------------------------------------------------------------------------
  Question category              Number of questions What it tests
  --------------------- ---------------------------- ---------------------
  `exact_term`                                    10 Retrieval of specific
                                                     terminology, names,
                                                     identifiers, or
                                                     phrases.

  `vector_search`                                 10 Semantic retrieval
                                                     when the question and
                                                     source wording may
                                                     differ.

  `multi_chunk`                                   10 Retrieval of
                                                     information that may
                                                     be distributed across
                                                     multiple chunks.
  ------------------------------------------------------------------------

The generation experiment compares:

-   **Generation models:** `gpt-oss:20b` and `qwen3:14b` (through Ollama
    in the current experiment).
-   **Retrieval modes:** `vector_only`, `hybrid`, and `hybrid_rerank`.
-   **Question set:** 30 questions.

This produces 30 × 2 × 3 = **180 generation cases** for a complete
experiment.

### Generation records

Generation results are saved as JSON Lines (`.jsonl`), with one record
per model/question/retrieval-mode combination. Records retain the
question and reference answer, generated answer, retrieved context,
sources, model and retrieval configuration, latency, status, and
identifiers used to map results to evaluations.

Generation records use a status of `success` or `failed`. Failed
generation records can be recovered and retried without rerunning
successful records.

### RAGAS evaluation

The current evaluation uses RAGAS `0.4.4` and four metrics:

  -----------------------------------------------------------------------
  Metric                              What it measures
  ----------------------------------- -----------------------------------
  **Faithfulness**                    Whether claims in the generated
                                      answer are supported by the
                                      retrieved context.

  **Context Precision**               Whether relevant retrieved chunks
                                      are ranked ahead of irrelevant
                                      chunks.

  **Context Recall**                  Whether the retrieved context
                                      contains the information needed to
                                      support the reference answer.

  **Answer Relevancy**                Whether the generated answer
                                      addresses the user's question.
  -----------------------------------------------------------------------

The current evaluation configuration uses:

-   **Judge LLM:** `atla/selene-mini:q8_0` through Ollama.
-   **Evaluation embedding model:** `bge-m3:latest` through Ollama.

These evaluation models have different roles from the retrieval models:

-   `all-MiniLM-L6-v2` embeds document chunks and queries for PageRAG
    retrieval.
-   `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks retrieved candidates.
-   `atla/selene-mini:q8_0` acts as the RAGAS judge.
-   `bge-m3:latest` supplies embeddings for RAGAS evaluation.

The RAGAS evaluation embedding model does not replace the application's
retrieval embedding model.

### Evaluation recovery and resume

The evaluation workflow supports two separate operations:

-   **Retry failed evaluations:** Re-evaluate records whose evaluation
    status is `failed`.
-   **Resume evaluation:** When resuming an interrupted evaluation,
    compare generation record IDs (`gr_id`) against existing evaluation
    records and evaluate only generation records that do not yet have an
    evaluation record.

Evaluation results are appended to `score.jsonl`. Each evaluation record
retains the corresponding generation record's `gr_id`, as well as its
own evaluation record ID (`er_id`). This makes it possible to trace a
score back to its generation result.

Failed generation records are handled by the generation recovery flow;
they are not passed to RAGAS as successful samples.

### Experiment artifacts

An experiment directory stores the configuration and generated/evaluated
records. The reporting step writes its output to a `reports/` directory
within that experiment.

A representative experiment layout is:

``` text
experiment_<n>/
├── config.json
├── generation_result.jsonl
├── score.jsonl
└── reports/
    ├── summary.json
    ├── average_score_groupby_model_mode.png
    └── average_score_groupby_question_type_mode.png
```

The exact artifact names are determined by the experiment runner and
reporting configuration.

### Reporting

The reporting module reads saved experiment artifacts; it does not call
the RAG application or RAGAS again.

It currently: 
- Filters to successful evaluation records.
 - Calculates mean metric scores grouped by generation model and retrieval mode.
  - Calculates mean metric scores grouped by question type and retrieval mode. 
-  Generates comparison charts. 
- Saves an aggregated summary in the experiment's `reports/` directory.

The charts are intended to help investigate questions such as: - Does
hybrid retrieval improve exact-term retrieval compared with vector-only
retrieval? - Does reranking improve context precision, and does it
affect context recall? - Do retrieval strategies behave differently for
semantic and multi-chunk questions? - Do the generation models respond
differently to the same retrieved context?

Metric values are evaluation signals, not guarantees of factual
correctness. RAGAS judge outputs can be imperfect, so low-scoring and
surprising examples should also be inspected at the question,
retrieved-context, and generated-answer level.

**Experiment observations and optimization results will be added after
the baseline results have been inspected.**

## Configuration and environment variables

Application settings are managed with Pydantic Settings. Values can be
supplied through environment variables or a `.env` file in the project
root.

The settings class uses the following configuration:

  ------------------------------------------------------------------------------------------------------------
  Variable                Default                                                      Description
  ----------------------- ------------------------------------------------------------ -----------------------
  `GEMINI_API_KEY`        `None`                                                       API key used when
                                                                                       calling Gemini.

  `OPENAI_API_KEY`        `None`                                                       API key used when
                                                                                       calling OpenAI.

  `DEBUG`                 `False`                                                      Enables or disables
                                                                                       application debug
                                                                                       behavior.

  `OLLAMA_BASE_URL`       `http://localhost:11434/v1`                                  Ollama
                                                                                       OpenAI-compatible API
                                                                                       base URL.

  `GEMINI_BASE_URL`       `https://generativelanguage.googleapis.com/v1beta/openai/`   Gemini
                                                                                       OpenAI-compatible API
                                                                                       base URL.
  ------------------------------------------------------------------------------------------------------------

Create a `.env` file in the project root when using providers that
require API keys:

``` dotenv
GEMINI_API_KEY=
OPENAI_API_KEY=
DEBUG=False
OLLAMA_BASE_URL=http://localhost:11434/v1
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

Leave an API key empty if that provider is not being used. Do not commit
`.env` or real API keys to version control.

The application settings load `.env` using UTF-8 encoding and ignore
extra environment variables not declared in the settings model.

### Ollama models

For the current local experiment, Ollama provides the generation, judge,
and evaluation-embedding models. Make sure Ollama is running and that
the required models are available locally before starting the
experiment.

The model names used by the current experiment include:

``` bash
ollama pull gpt-oss:20b
ollama pull qwen3:14b
ollama pull atla/selene-mini:q8_0
ollama pull bge-m3:latest
```

Model availability and hardware requirements depend on the machine
running Ollama.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

Clone the repository and install dependencies:

``` bash
git clone https://github.com/Aditya01-crypto/PageRAG.git
cd PageRAG
uv sync
```

Create and configure `.env` as described above.

Run the FastAPI application:

``` bash
uv run pagerag
```

The API is served at:

``` text
http://127.0.0.1:8000
```

Interactive documentation:

``` text
http://127.0.0.1:8000/docs
```

The first run may download the sentence-transformer embedding and
cross-encoder reranker models from Hugging Face. This can make the first
startup slower than subsequent runs.

## Project structure

The project is organized into API, core RAG functionality, and
evaluation modules. The following is a high-level view; individual
filenames may evolve as the project develops.

``` text
.
├── src/
│   └── pagerag/
│       ├── core/
│       │   ├── config.py                  # Application settings and environment configuration
│       │   ├── resources.py               # Shared application resources and lifecycle management
│       │   └── schemas.py                 # Pydantic schemas for API requests, responses, and domain models
│       │
│       ├── eval/
│       │   ├── configs/
│       │   │   └── default.yaml           # Default generation and evaluation experiment configuration
│       │   │
│       │   ├── eval_set/
│       │   │   ├── questions.json         # Evaluation questions with ground-truth answers and metadata
│       │   │   ├── test_eval.json         # Test dataset for validating the evaluation pipeline
│       │   │   └── unanswerable.json      # Unanswerable questions for testing abstention behavior
│       │   │
│       │   ├── evaluation/
│       │   │   ├── dataset_builder.py     # Maps generation outputs into RAGAS evaluation datasets
│       │   │   ├── eval_runner.py         # Runs metric evaluation in batches and coordinates scoring
│       │   │   ├── ragas_evaluator.py     # Configures judge LLM, embeddings, and RAGAS metrics
│       │   │   ├── recovery.py            # Recovers failed or incomplete evaluation records
│       │   │   └── result_writer.py       # Persists evaluation scores and evaluation status to JSONL
│       │   │
│       │   ├── generation/
│       │   │   ├── dataset_loader.py      # Loads and prepares questions for generation experiments
│       │   │   ├── experiment_config.py   # Parses and validates experiment configuration
│       │   │   ├── experiment_manager.py  # Creates experiment directories and manages experiment setup
│       │   │   ├── rag_adapter.py         # Adapts the application RAG pipeline for evaluation runs
│       │   │   ├── recovery.py            # Recovers failed generation records and retries requests
│       │   │   ├── result_writer.py       # Persists generated answers, contexts, and metadata to JSONL
│       │   │   └── runner.py              # Executes generation experiments across models and retrieval modes
│       │   │
│       │   ├── reporting/
│       │   │   ├── __init__.py
│       │   │   ├── analysis.py            # Aggregates evaluation metrics and prepares comparison data
│       │   │   ├── data_loader.py         # Loads experiment configurations and generation/evaluation results
│       │   │   ├── report_generation.py   # Orchestrates report creation and exports experiment summaries
│       │   │   └── visualizer.py          # Generates metric comparison charts and visualizations
│       │   │
│       │   ├── __init__.py
│       │   ├── recovery_utils.py          # Shared utilities for JSONL result handling and recovery
│       │   └── run_eval.py                # Main entry point for running generation, evaluation, and recovery
│       │
│       ├── generation/
│       │   ├── embeddings.py              # Embedding model initialization and embedding operations
│       │   └── llm.py                     # LLM client initialization and answer generation
│       │
│       ├── retrieval/
│       │   ├── hybrid.py                  # Hybrid retrieval combining vector search and BM25 using RRF
│       │   ├── reranker.py                # Cross-encoder-based reranking of retrieved candidates
│       │   └── retrieve.py                # Core vector retrieval and retrieval-mode orchestration
│       │
│       ├── routers/
│       │   ├── documents.py               # API routes for document ingestion and management
│       │   └── query.py                   # API route for submitting RAG queries
│       │
│       ├── service/
│       │   ├── chunker.py                 # Splits extracted documents into overlapping text chunks
│       │   ├── extract.py                 # Extracts text from supported document formats
│       │   ├── rag.py                     # Coordinates retrieval, context preparation, and answer generation
│       │   └── vectorstore.py             # Chroma vector store operations and collection management
│       │
│       └── main.py                        # FastAPI application entry point and lifespan setup
│
├── pyproject.toml                         # Project metadata, dependencies, and tooling configuration
└── README.md                              # Project overview, architecture, setup, and usage documentation
```

## Design notes

-   **Retrieval is independent of FastAPI request state.** Query
    execution receives its dependencies explicitly, so it can be reused
    by API routes and evaluation scripts.
-   **Application resources have a managed lifecycle.** A shared
    resource builder creates the vector collection, BM25 index and LLM
    clients; LLM clients are closed when the context exits.
-   **Generation and evaluation are separate stages.** Generated answers
    are persisted before evaluation, so evaluation can be rerun without
    regenerating answers.
-   **JSONL provides incremental persistence.** Each generation or
    evaluation result is stored as an individual JSON object per line.
-   **Stable identifiers connect pipeline stages.** Evaluation records
    retain the generation record ID (`gr_id`) to map scores back to
    their source generation.
-   **Recovery is explicit.** Failed generation and evaluation records
    can be retried, while evaluation resume skips records that already
    have an evaluation result.
-   **Reporting is offline.** It operates on saved experiment artifacts
    and does not invoke the generation or evaluation pipeline.

## Lessons from building it

-   **Chunk size must fit the embedding model's input limit.**
    `all-MiniLM-L6-v2` has a limited input length. The original 367-word
    chunks exceeded the useful input window, so the end of each chunk
    was not represented in its embedding. Reducing chunks to 165 words
    fixed a retrieval failure involving the Transformer's feed-forward
    dimension.
-   **Hybrid retrieval needs consistent text and chunk identity.** BM25
    tokenization, stored chunk text and chunk IDs must remain consistent
    so fusion can correctly identify the same chunk across retrieval
    methods.
-   **Retrieval and evaluation embeddings serve different purposes.**
    The embedding model used by the RAG application is not automatically
    the right choice for RAGAS evaluation.
-   **A resumable pipeline needs traceable records.** Persisting one
    result per JSONL line and carrying stable IDs across stages makes
    interrupted experiments easier to recover.

## Known limitations

-   The BM25 index is in memory and process-local. Multiple API workers
    can hold stale indexes after document changes; use a single worker
    with the current design.
-   The BM25 index is rebuilt in full after an upload or delete, which
    is suitable for a small collection but may become expensive as the
    corpus grows.
-   PDFs are extracted as text; scanned PDFs require OCR, which is not
    currently included.
-   The API does not currently provide authentication.
-   Chroma uses a synchronous client, with blocking operations moved to
    worker threads where needed.
-   The evaluation dataset is currently small (30 questions). Its
    results are useful for iterative engineering comparisons but should
    not be treated as a broad benchmark.
-   RAGAS metrics depend on an LLM judge and can contain evaluation
    noise. Important findings should be checked against individual
    questions and retrieved contexts.

## Roadmap

-   Inspect the baseline experiment results and document observations.
-   Run targeted retrieval and generation optimization experiments,
    comparing each against the saved baseline.
-   Add a command-line interface for running generation, evaluation,
    recovery and reporting workflows.
-   Expand the evaluation dataset and add more varied documents and
    question types.
-   Explore configurable chunk size and overlap.
-   Investigate BM25 index persistence or incremental updates for larger
    document collections.
-   Add OCR support for scanned PDFs.
-   Add API authentication.
