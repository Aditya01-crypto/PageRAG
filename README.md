# PageRAG

PageRAG is a document question-answering application with a FastAPI API
and an evaluation pipeline for systematically comparing retrieval
strategies and generation models.

Upload PDF or DOCX documents, ask questions, and receive answers
grounded in the retrieved document context, along with source
information. The project supports three retrieval modes and includes a
repeatable generation and RAGAS evaluation workflow for measuring
retrieval and answer quality.

## Table of Contents

- [Features](#features)
- [Retrieval Strategies](#retrieval-strategies)
- [How It Works](#how-it-works)
  - [Document Ingestion](#document-ingestion)
  - [Query and Generation](#query-and-generation)
  - [Core Retrieval Components](#core-retrieval-components)
- [API](#api)
  - [Query Request](#query-request)
  - [Example Requests](#example-requests)
- [Evaluation Pipeline](#evaluation-pipeline)
  - [Experiment Design](#experiment-design)
  - [Generation Records](#generation-records)
  - [RAGAS Evaluation](#ragas-evaluation)
    - [Evaluation Models](#evaluation-models)
    - [Why Use a Separate Evaluation Embedding Model?](#why-use-a-separate-evaluation-embedding-model)
    - [Judge Configuration](#judge-configuration)
  - [Evaluation Recovery and Resume](#evaluation-recovery-and-resume)
  - [Experiment Artifacts](#experiment-artifacts)
  - [Reporting](#reporting)
- [Configuration and Environment Variables](#configuration-and-environment-variables)
- [Reproducing the Evaluation](#reproducing-the-evaluation)
  - [Hardware](#hardware)
  - [Dataset](#dataset)
  - [Download the Required Ollama Models](#1-download-the-required-ollama-models)
  - [Create the 32K-Context Judge Model](#2-create-the-32k-context-judge-model)
  - [Experiment Configuration](#3-experiment-configuration)
  - [Customizing the Experiment](#customizing-the-experiment)
  - [Evaluation Execution](#4-evaluation-execution)
- [Experiment Comparison](#experiment-comparison)
- [Setup](#setup)
- [Project Structure](#project-structure)
- [Evaluation Results](#evaluation-results)
  - [Results by Generation Model and Retrieval Mode](#results-by-generation-model-and-retrieval-mode)
  - [Results by Question Category and Retrieval Mode](#results-by-question-category-and-retrieval-mode)
  - [Overall Observations](#overall-observations)
  - [Evaluation Limitations](#evaluation-limitations)
- [Evaluation Debugging and Improvements](#evaluation-debugging-and-improvements)
  - [Investigating Inconsistent Retrieval Evaluation Scores](#1-investigating-inconsistent-retrieval-evaluation-scores)
  - [Identifying Repetitive Judge Generation](#2-identifying-repetitive-judge-generation)
  - [Reducing Repetitive Generation with Frequency Penalty](#3-reducing-repetitive-generation-with-frequency-penalty)
  - [Handling Ollama Evaluation Concurrency](#4-handling-ollama-evaluation-concurrency)
  - [Outcome](#5-outcome)
- [Design Notes](#design-notes)
- [Lessons from Building It](#lessons-from-building-it)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)

## Features

- PDF and DOCX document ingestion.
- Word-based text chunking and local sentence-transformer embeddings.
- Persistent Chroma vector storage.
- BM25 keyword retrieval and Reciprocal Rank Fusion (RRF).
- Optional cross-encoder reranking.
- Multiple LLM providers through configurable clients.
- Streaming and non-streaming question answering.
- Experiment generation across models and retrieval modes.
- RAGAS evaluation with resumable evaluation and failed-record
  recovery.
- Experiment reports with metric aggregations and charts.

## Retrieval strategies

PageRAG supports three retrieval modes:

| Mode | Retrieval process |
| :--- | :--- |
| `vector_only` | Dense vector similarity search for semantically related chunks. |
| `hybrid` | Vector search and BM25 keyword search, combined using Reciprocal Rank Fusion (RRF). |
| `hybrid_rerank` | Hybrid retrieval followed by cross-encoder reranking; the highest-ranked chunks are passed to the generation model. |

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

```text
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

```text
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

- **Extraction:** `pypdf` and `python-docx` extract text from PDF and
  DOCX files. Extraction work is kept off the asynchronous event loop.
- **Chunking:** Text is split into word-based chunks of 165 words with
  33 words of overlap. Chunk IDs follow the `{filename}_chunk_{n}`
  convention.
- **Embeddings:** `all-MiniLM-L6-v2` creates 384-dimensional
  embeddings locally.
- **Vector store:** Chroma uses a persistent client and cosine
  distance; the default storage directory is `./doc_db`.
- **Keyword retrieval:** `rank-bm25` with `BM25Okapi` provides
  keyword-based retrieval. The tokenizer lowercases text and strips
  edge punctuation. The BM25 index is held in memory and rebuilt after
  document changes.
- **Fusion:** Reciprocal Rank Fusion (RRF), with `k = 60`, combines
  ranked results by chunk ID without directly comparing scores from
  different retrieval systems.
- **Reranking:** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores
  query/chunk pairs and reorders hybrid candidates.
- **Generation:** Configurable LLM clients support the configured
  providers. Ollama is accessed through its OpenAI-compatible API;
  Gemini uses its OpenAI-compatible endpoint.

## API

Interactive API documentation is available at `/docs` while the FastAPI
server is running.

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | List available endpoints. |
| `POST` | `/documents/upload` | Upload a PDF or DOCX document. Uploading a file with the same name replaces its existing chunks. |
| `GET` | `/documents/` | List uploaded documents. Supports pagination parameters such as `skip` and `limit`. |
| `DELETE` | `/documents/{doc_name}` | Delete a document and its chunks. |
| `POST` | `/query/` | Ask a question and receive an answer with source information. |
| `POST` | `/query/stream` | Stream an answer using server-sent events. |
| `POST` | `/query/chunks` | Inspect retrieved chunks without invoking the generation LLM. Only in DEBUG mode |

### Query request

The query endpoint accepts a request similar to:

```json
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

| Field | Description |
| :--- | :--- |
| `query` | User question; must contain at least 5 characters. |
| `provider` | Configured generation provider, such as `ollama`, `gemini`, or `openai`. |
| `model` | Model identifier understood by the selected provider. |
| `mode` | `vector_only`, `hybrid`, or `hybrid_rerank`. |
| `fetch_k` | Number of candidates requested from each retrieval strategy. |
| `top_k` | Number of final chunks passed to the generation model. |
| `token_limit` | Maximum generation output-token limit. |

The exact defaults are defined by the application's request schema and
configuration.

### Example requests

Upload a PDF document:

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -H "X-API-Key: your-generated-api-key" \
  -F "file=@Attention.pdf"
```

### Ask a Question

Send a question to the RAG pipeline:

```bash
curl -X POST http://127.0.0.1:8000/query/ \
  -H "X-API-Key: your-generated-api-key" \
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

The evaluation dataset contains 30 manually curated questions derived
from three commercially published books.

Questions and reference answers were independently authored using
information from the source documents. The reference answers are
paraphrased rather than reproduced verbatim.

Each question includes:
- A question ID.
- A question.
- A human-written reference answer (ground truth).
- A question category.
- Source document metadata.
- Supporting chapter and page references.

The dataset covers three question categories:

| Question category | Number of questions | What it tests |
| :--- | :---: | :--- |
| `exact_term` | 10 | Retrieval of specific terminology, names, identifiers, or phrases. |
| `semantic` | 10 | Semantic retrieval when the question wording differs from the source wording. |
| `multi_chunk` | 10 | Retrieval of information distributed across multiple document chunks. |

The generation experiment compares:

- **Generation models:** `gpt-oss:20b` and `qwen3:14b`, using Ollama.
- **Retrieval modes:** `vector_only`, `hybrid`, and `hybrid_rerank`.
- **Question set:** 30 questions.

This produces:

30 questions × 2 generation models × 3 retrieval modes =
**180 generation cases**.

Both generation models are evaluated against the same questions,
reference answers, and retrieval configurations.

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

The evaluation pipeline uses RAGAS `0.4.4` to assess retrieval quality
and generated-answer quality.

Four metrics are used:

| Metric | What it measures |
| :--- | :--- |
| **Faithfulness** | Whether claims in the generated answer are supported by the retrieved context. |
| **Context Precision** | Whether relevant retrieved chunks are ranked ahead of irrelevant chunks. |
| **Context Recall** | Whether the retrieved context contains the information needed to support the reference answer. |
| **Answer Relevancy** | Whether the generated answer addresses the user's question. |

#### Evaluation models

The evaluation pipeline uses two separate models:

- **Judge LLM:** `selene-32k:latest`, based on `atla/selene-mini:q8_0`.
- **Evaluation embedding model:** `bge-m3:latest`.

The judge model was selected because Atla Selene Mini is specifically
post-trained as a language model judge rather than being a general-purpose
chat model.

Its technical report describes evaluation across 11 benchmarks covering
absolute scoring, classification, and pairwise preference tasks. It
also produces critiques alongside judgments, making it useful for
investigating evaluation decisions.

The model is based on Llama 3.1 8B and was trained using supervised
fine-tuning and a DPO-based objective with synthetically generated
critiques.

References:
- [Atla Selene Mini paper](https://arxiv.org/abs/2501.17195)
- [Atla Selene Mini model card](https://huggingface.co/AtlaAI/Selene-1-Mini-Llama-3.1-8B)
- [Atla Selene Mini introduction](https://huggingface.co/blog/AtlaAI/selene-1-mini)

The model was run locally through Ollama to keep the evaluation
workflow local and avoid sending evaluation inputs to an external
LLM API.

#### Why use a separate evaluation embedding model?

The embedding models used by the application and the evaluation
pipeline serve different purposes:

- `all-MiniLM-L6-v2` embeds document chunks and queries for PageRAG
  retrieval.
- `cross-encoder/ms-marco-MiniLM-L-6-v2` reranks retrieved candidates.
- `selene-32k:latest` acts as the RAGAS judge.
- `bge-m3:latest` supplies embeddings for RAGAS evaluation.

The RAGAS embedding model does not replace the application's
retrieval embedding model.

#### Judge configuration

The judge model uses a 32K context window and the following
generation settings:

- Context window: `32768`
- Maximum output tokens: `8192`
- Temperature: `0.0`
- Frequency penalty: `0.3`
- Structured output mode: `instructor.Mode.MD_JSON`
- Evaluation concurrency: `1`

The frequency penalty was introduced after investigating repetitive
judge outputs. The change helped reduce repeated text and improved
the stability of the evaluation runs.

The evaluation pipeline also serializes judge requests when using
Ollama to avoid excessive concurrent requests and request timeouts.

### Evaluation recovery and resume

The evaluation workflow supports two separate operations:

- **Retry failed evaluations:** Re-evaluate records whose evaluation
  status is `failed`.
- **Resume evaluation:** When resuming an interrupted evaluation,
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

```text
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
- Generates comparison charts.
- Saves an aggregated summary in the experiment's `reports/` directory.

The charts are intended to help investigate questions such as:

- Does hybrid retrieval improve exact-term retrieval compared with vector-only retrieval?
- Does reranking improve context precision, and does it affect context recall?
- Do retrieval strategies behave differently for semantic and multi-chunk questions?
- Do the generation models respond differently to the same retrieved context?

Metric values are evaluation signals, not guarantees of factual
correctness. RAGAS judge outputs can be imperfect, so low-scoring and
surprising examples should also be inspected at the question,
retrieved-context, and generated-answer level.


## Configuration and environment variables

Application settings are managed with Pydantic Settings. Values can be
supplied through environment variables or a `.env` file in the project
root.

PageRAG uses environment variables for application settings, API authentication, and LLM provider configuration.

Create a `.env` file in the project root using the provided example:

```bash
cp .env.example .env
```

### Environment Variables

| Variable | Default | Required | Description |
| :--- | :--- | :--- | :--- |
| `PAGE_RAG_API_KEY` | `None` | Yes | API key used to authenticate incoming requests. |
| `DEBUG` | `False` | No | Enables or disables application debug behavior. |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | No | Ollama OpenAI-compatible API base URL. |
| `GEMINI_API_KEY` | `None` | No | API key used when calling Google Gemini. |
| `GEMINI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | No | Gemini OpenAI-compatible API base URL. |
| `OPENAI_API_KEY` | `None` | No | API key used when calling OpenAI. |

### API Key Generation

PageRAG uses API-key authentication to protect its document and query endpoints.

Generate a secure API key using the provided script:

```bash
uv run python scripts/generate_api_key.py
```

Copy the generated key into your `.env` file:

```dotenv
PAGE_RAG_API_KEY=your-generated-api-key
```

### Authentication

All protected API endpoints require an API key passed through the `X-API-Key` HTTP header.

Example request:

```bash
curl -X GET "http://localhost:8000/your-endpoint" \
  -H "X-API-Key: your-generated-api-key"
```

Requests with a missing or invalid API key receive an HTTP `401 Unauthorized` response.

### Security Notes

- Keep your `.env` file private and never commit it to version control.
- Never expose your API key in client-side applications or public repositories.
- Configure only the LLM provider credentials you intend to use.


Leave an API key empty if that provider is not being used. Do not commit
`.env` or real API keys to version control.

The application settings load `.env` using UTF-8 encoding and ignore
extra environment variables not declared in the settings model.

## Reproducing the evaluation

The following setup describes the local environment and model
configuration used for the evaluation experiment.


#### Hardware

The experiments were performed on a machine with:

- GPU VRAM: 16 GB
- Local inference runtime: Ollama

Model loading and evaluation were performed with this hardware
configuration. Actual inference performance and memory usage may
vary depending on the GPU, Ollama version, model quantization,
context window, and other running processes.

#### Dataset
The source materials used to construct the dataset are:

- *Unlimited Memory*
- *Robust Python*
- *The Laws of Human Nature*

The original copyrighted source documents are not distributed
with this repository. The dataset contains independently written
questions, paraphrased reference answers, and source-location
metadata.

#### 1. Download the required Ollama models

Install Ollama and make sure the Ollama service is running.

Download the generation, judge, and evaluation embedding models:

```bash
ollama pull gpt-oss:20b
ollama pull qwen3:14b
ollama pull atla/selene-mini:q8_0
ollama pull bge-m3:latest
```

The generation models are:
- `gpt-oss:20b`
- `qwen3:14b`

The judge model is based on the `Q8_0` quantized `atla/selene-mini:q8_0` model.

#### 2. Create the 32K-context judge model

The evaluation uses a custom Ollama model derived from `atla/selene-mini:q8_0`, with its context window configured to 32K.

Create a file named `Modelfile`:

```bash
printf "FROM atla/selene-mini:q8_0\nPARAMETER num_ctx 32768\n" > Modelfile
```

Create the custom model:

```bash
ollama create selene-32k:latest -f Modelfile
```

This creates the `selene-32k:latest` model used by the evaluation configuration.

#### 3. Experiment configuration

The experiment configuration used for the evaluation:

```yaml
provider: ollama

modes:
  - vector_only
  - hybrid
  - hybrid_rerank

models:
  - gpt-oss:20b
  - qwen3:14b

gen:
  top_k: 8
  fetch_k: 20
  token_limit: 2000

eval:
  provider: ollama
  judge_model: selene-32k:latest
  embedding_model: bge-m3:latest

dataset: src/pagerag/eval/eval_set/questions.json
```

#### Customizing the Experiment

Want to run experiments with different generation models, judge models, or retrieval configurations? 
You can customize the evaluation setup by editing default.yaml, located in src/pagerag/eval/configs/.

For example, you can:
- Change the generation models being evaluated.
- Switch the LLM provider.
- Select a different RAGAS judge model.
- Change the evaluation embedding model.
- Adjust retrieval parameters such as `top_k` and `fetch_k`.
- Modify the retrieval modes included in the experiment.

The evaluation pipeline reads these settings from the configuration file, so you can experiment with different setups without modifying the pipeline implementation.

#### 4. Evaluation execution

After installing the project dependencies and configuring the environment, run the evaluation cli entry point:

#### Common CLI Commands (`eval-rag`)

| Goal | Command |
| :--- | :--- |
| **Full run (auto `exp_dir`, `gen` + `eval`)** | `uv run eval-rag` |
| **Full run in a specific directory** | `uv run eval-rag --exp-dir src/pagerag/eval/result/experiment_1` |
| **Run only generation** | `uv run eval-rag --pipeline gen --exp-dir src/pagerag/eval/result/experiment_1` |
| **Run only evaluation** | `uv run eval-rag --pipeline eval --exp-dir src/pagerag/eval/result/experiment_1` |
| **Resume pending evaluations** | `uv run eval-rag --pipeline eval --resume-eval --exp-dir src/pagerag/eval/result/experiment_1` |
| **Retry failed `gen` & `eval` items** | `uv run eval-rag --retry --exp-dir src/pagerag/eval/result/experiment_1` |
| **Retry only failed `eval` items** | `uv run eval-rag --retry --pipeline eval --exp-dir src/pagerag/eval/result/experiment_1` |
| **Generate & show report** | `uv run eval-rag --report --exp-dir src/pagerag/eval/result/experiment_1` |

The experiment runner uses the configured dataset, generation
models, and retrieval modes to produce generation records.

The evaluation stage then scores the successful generation records
using the configured RAGAS metrics.

The pipeline supports incremental JSONL persistence, failed-record
recovery, and resuming interrupted evaluations.

### Purpose of each Ollama models

The evaluation uses Ollama for local generation, judging, and
evaluation embeddings.

| Purpose | Model |
| :--- | :--- |
| Generation | `gpt-oss:20b` |
| Generation | `qwen3:14b` |
| Judge | `selene-32k:latest` |
| Judge base model | `atla/selene-mini:q8_0` |
| Evaluation embeddings | `bge-m3:latest` |

The judge model is a custom Ollama model created from
`atla/selene-mini:q8_0` with a 32K context window.

See [Reproducing the evaluation](#reproducing-the-evaluation)
for model download and setup instructions.

## Experiment Comparison

PageRAG supports comparing the evaluation results of two experiments to analyze the impact of configuration changes on RAGAS metrics.

The comparison module evaluates a candidate experiment against a baseline experiment, identifying positive and negative changes across different question types, retrieval modes, and models.

### CLI Arguments

| Argument | Description |
| :--- | :--- |
| `--cmp` | Enables comparison mode between two experiments. |
| `--base-dir` | Path to the baseline experiment's results directory. |
| `--cand-dir` | Path to the candidate experiment's results directory. |

### Usage

```bash
uv run eval-rag --cmp \
    --base-dir path/to/base_experiment \
    --cand-dir path/to/candidate_experiment
```

### Comparison Output

When comparison mode is enabled, PageRAG:

1. Loads the evaluation results from both experiment directories.
2. Identifies configuration differences between the baseline and candidate experiments.
3. Compares RAGAS metrics to identify improvements and regressions.
4. Generates visual comparisons across:
   - Question Type × Retrieval Mode
   - Model × Retrieval Mode
5. Saves the generated SVG visualizations in a `comparison_result/` directory inside the candidate experiment directory.

#### Output Structure

```text
candidate_experiment/
│
├── config.json
├── generation_result.jsonl
├── score.jsonl
│
└── comparison_result/
    ├── base_expVscandidate_exp_mm.svg  #Groupby Model Mode 
    └── base_expVscandidate_exp_qtm.svg #Groupby QuestionType Mode
```

This makes it easier to evaluate the impact of individual configuration changes and systematically compare different RAG experiment configurations.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

Clone the repository and install dependencies:

```bash
git clone https://github.com/Aditya01-crypto/PageRAG.git
cd PageRAG
uv sync
```

Create and configure `.env` as described above.

Run the FastAPI application:

```bash
uv run pagerag
```

The API is served at:

```text
http://127.0.0.1:8000
```

Interactive documentation:

```text
http://127.0.0.1:8000/docs
```

The first run may download the sentence-transformer embedding and
cross-encoder reranker models from Hugging Face. This can make the first
startup slower than subsequent runs.

## Project structure

The project is organized into API, core RAG functionality, and
evaluation modules. The following is a high-level view; individual
filenames may evolve as the project develops.

```text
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
│       │   │   ├── data_loader.py         # Loads experiment configurations and evaluation results
│       │   │   ├── report_generation.py   # Orchestrates report creation and exports experiment summaries
│       │   │   └── visualizer.py          # Generates metric comparison charts and visualizations
│       │   │
│       │   ├── __init__.py
│       │   ├── recovery_utils.py          # Shared utilities for JSONL result handling and recovery
│       │   └── run_eval.py                # Entry point for running generation, evaluation, and recovery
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
├── scripts/
│    └── generate_api_key.py               # Generate a secure API key for application authentication
│     
├── pyproject.toml                         # Project metadata, dependencies, and tooling configuration
├── README.md                              # Project overview, architecture, setup, and usage documentation
└── .env.example
```
## Evaluation Results

The evaluation compares two generation models across three retrieval
strategies using the same 30-question dataset.

Each model/retrieval-mode combination contains 30 evaluated questions,
resulting in 180 generation and evaluation cases.

Four RAGAS metrics were used:

- Faithfulness
- Context Precision
- Context Recall
- Answer Relevancy

### Results by generation model and retrieval mode

| Generation Model | Retrieval Mode | Faithfulness | Context Precision | Context Recall | Answer Relevancy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `gpt-oss:20b` | `vector_only` | 0.7085 | 0.6447 | 0.9671 | 0.7921 |
| `gpt-oss:20b` | `hybrid` | 0.8060 | 0.6548 | 0.9484 | 0.8494 |
| `gpt-oss:20b` | `hybrid_rerank` | 0.7812 | 0.6831 | 0.9933 | 0.8107 |
| `qwen3:14b` | `vector_only` | 0.8038 | 0.6447 | 0.9671 | 0.8334 |
| `qwen3:14b` | `hybrid` | 0.8622 | 0.6548 | 0.9484 | 0.8516 |
| `qwen3:14b` | `hybrid_rerank` | **0.9253** | **0.6831** | **0.9933** | **0.8685** |

Each row represents the average across 30 questions.

### Results by question category and retrieval mode

The following results aggregate both generation models. Each
question-category/retrieval-mode group contains 20 evaluations:
10 questions × 2 generation models.

| Question Category | Retrieval Mode | Faithfulness | Context Precision | Context Recall | Answer Relevancy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `exact_term` | `vector_only` | 0.7091 | 0.5272 | 0.9500 | 0.7798 |
| `exact_term` | `hybrid` | 0.8604 | 0.7131 | 0.9167 | 0.8694 |
| `exact_term` | `hybrid_rerank` | 0.8649 | 0.7548 | 1.0000 | 0.8808 |
| `semantic` | `vector_only` | 0.7077 | 0.7326 | 0.9800 | 0.7657 |
| `semantic` | `hybrid` | 0.7868 | 0.6202 | 1.0000 | 0.7822 |
| `semantic` | `hybrid_rerank` | 0.7650 | 0.6351 | 0.9800 | 0.7348 |
| `multi_chunk` | `vector_only` | 0.8517 | 0.6743 | 0.9714 | 0.8928 |
| `multi_chunk` | `hybrid` | 0.8549 | 0.6310 | 0.9286 | 0.8999 |
| `multi_chunk` | `hybrid_rerank` | **0.9298** | 0.6596 | **1.0000** | **0.9032** |

### Overall observations

#### 1. Generation model comparison

`qwen3:14b` achieved higher Faithfulness and Answer Relevancy
than `gpt-oss:20b` across all three retrieval configurations.

The largest Faithfulness difference occurred with hybrid retrieval
and reranking:

- `qwen3:14b`: 0.9253
- `gpt-oss:20b`: 0.7812

This suggests that generation model selection has a substantial
effect on answer quality, even when the retrieval configuration
is held constant.

#### 2. Hybrid retrieval compared with vector-only retrieval

Hybrid retrieval improved Faithfulness and Answer Relevancy for
both generation models.

For `gpt-oss:20b`:

- Faithfulness increased from 0.7085 to 0.8060.
- Answer Relevancy increased from 0.7921 to 0.8494.

For `qwen3:14b`:

- Faithfulness increased from 0.8038 to 0.8622.
- Answer Relevancy increased from 0.8334 to 0.8516.

However, Context Recall decreased slightly from 0.9671 to 0.9484.

This indicates that combining keyword and vector retrieval did
not improve every retrieval metric in this experiment.

#### 3. Hybrid retrieval with reranking

Hybrid retrieval with cross-encoder reranking achieved the
highest Context Precision and Context Recall across the three
retrieval modes:

- Context Precision: 0.6831
- Context Recall: 0.9933

These scores were shared across both generation models because
the same question, reference answer, and retrieved contexts were
used for the retrieval evaluation.

Reranking also produced the highest Faithfulness and Answer
Relevancy for `qwen3:14b`:

- Faithfulness: 0.9253
- Answer Relevancy: 0.8685

However, reranking did not improve every generation metric for
`gpt-oss:20b`. Its Faithfulness and Answer Relevancy were lower
than those obtained with standard hybrid retrieval.

This demonstrates that an improvement in retrieval metrics does
not necessarily translate into an improvement in every
generation-quality metric.

#### 4. Exact-term questions

Hybrid retrieval with reranking performed best for exact-term
questions across all four metrics:

- Faithfulness: 0.8649
- Context Precision: 0.7548
- Context Recall: 1.0000
- Answer Relevancy: 0.8808

Vector-only retrieval had notably lower Context Precision
(0.5272), suggesting that combining keyword retrieval with
semantic retrieval was useful for questions involving specific
terms and phrases.

#### 5. Semantic questions

Semantic questions showed a different pattern.

Vector-only retrieval achieved the highest Context Precision
(0.7326), while standard hybrid retrieval achieved the highest
Faithfulness (0.7868), Context Recall (1.0000), and Answer
Relevancy (0.7822).

Reranking did not improve these metrics over standard hybrid
retrieval for this question category.

This suggests that the effectiveness of a retrieval strategy
depends on the nature of the question and the information being
retrieved.

#### 6. Multi-chunk questions

Hybrid retrieval with reranking performed particularly well
for multi-chunk questions:

- Faithfulness: 0.9298
- Context Recall: 1.0000
- Answer Relevancy: 0.9032

Vector-only retrieval achieved slightly higher Context Precision
(0.6743 compared with 0.6596).

The results suggest that reranking helped the system retrieve
and use information distributed across multiple chunks, although
it did not achieve the highest precision for this category.

### Evaluation limitations

- The evaluation dataset contains 30 questions. The results are
  useful for comparing configurations on this dataset, but they
  are not statistically conclusive or representative of every
  document collection.
- RAGAS metrics depend on an LLM judge and should be interpreted
  as evaluation estimates rather than definitive measures of
  factual correctness.
- Different judge models, prompts, and inference configurations
  may produce different scores.
- Average scores can hide individual failures. Important findings
  should be investigated using individual questions, generated
  answers, retrieved contexts, and judge outputs.

## Evaluation Debugging and Improvements

During the evaluation process, several issues were identified
that affected the reliability and execution of the RAGAS pipeline.

### 1. Investigating inconsistent retrieval evaluation scores

During the initial evaluation, Context Precision and Context Recall
sometimes produced different scores for the same question across
different generation-model groups.

This was unexpected because the retrieval evaluation inputs were
identical:

- Same question.
- Same reference answer.
- Same retrieved context chunks.
- Same chunk ordering.

The generated answers differed, but Context Precision and
Context Recall evaluate the retrieved context against the
question and reference answer rather than the generated answer.

To investigate the discrepancy, repeated evaluations were
performed on the same samples.

The investigation showed that the judge model's outputs were
not always consistent across repeated evaluations.

### 2. Identifying repetitive judge generation

The next step was to inspect the judge model's raw output before
it was parsed into the structured format expected by RAGAS.

This revealed repetitive generation behavior: the judge sometimes
repeated phrases and sentences multiple times within a response.

This repetition increased output length and contributed to
structured-output parsing failures and context/token-related
errors.

This behavior is commonly described as repetition degeneration
or repetitive generation.

### 3. Reducing repetitive generation with frequency penalty

The judge configuration was adjusted by introducing a
frequency penalty of `0.3`, while retaining a temperature of
`0.0`.

The frequency penalty discourages the model from repeatedly
generating tokens that have already appeared in its output.

After this change, the observed judge outputs became more stable
and the repetitive-output problem was reduced.

This was an empirical configuration improvement rather than
proof that frequency penalty alone eliminates all judge
inconsistency.

The final judge configuration also used:

- A 32K context window.
- An 8192-token maximum output limit.
- Instructor structured output using `MD_JSON`.

### 4. Handling Ollama evaluation concurrency

Another issue appeared when evaluating multiple samples concurrently.

The evaluation runner used `asyncio.gather()` to schedule multiple
sample evaluations. Each sample required four metric evaluations,
which resulted in multiple judge requests being sent to Ollama.

Unlike a hosted inference service with substantial parallel
serving capacity, the local Ollama setup could become a bottleneck
when several judge requests were submitted concurrently.

This led to request delays and connection errors.

The evaluation pipeline was adjusted to use an
`asyncio.Semaphore(1)` around sample evaluation.

This allowed the runner to retain its asynchronous structure
while serializing sample evaluations, limiting concurrent judge
work to one sample at a time.

After this change, the evaluation ran more reliably without
the same concurrency-related timeouts.

### 5. Outcome

The debugging process improved the reliability of the evaluation
workflow through:

- Inspecting raw judge outputs instead of relying only on
  parser exceptions.
- Reducing repetitive generation with a frequency penalty.
- Increasing the configured context and output-token limits.
- Limiting concurrent judge evaluations when using local Ollama.
- Re-running the evaluation against the existing generation
  results rather than regenerating all answers.

In the subsequent evaluation, Context Precision and Context Recall
aggregates were consistent across generation models for each
retrieval mode, as expected when the retrieval inputs were
identical.

This investigation highlighted an important consideration:
evaluation scores are influenced not only by the RAG pipeline
being measured, but also by the reliability and behavior of the
evaluation model itself.

## Design notes

- **Retrieval is independent of FastAPI request state.** Query
  execution receives its dependencies explicitly, so it can be reused
  by API routes and evaluation scripts.
- **Application resources have a managed lifecycle.** A shared
  resource builder creates the vector collection, BM25 index and LLM
  clients; LLM clients are closed when the context exits.
- **Generation and evaluation are separate stages.** Generated answers
  are persisted before evaluation, so evaluation can be rerun without
  regenerating answers.
- **JSONL provides incremental persistence.** Each generation or
  evaluation result is stored as an individual JSON object per line.
- **Stable identifiers connect pipeline stages.** Evaluation records
  retain the generation record ID (`gr_id`) to map scores back to
  their source generation.
- **Recovery is explicit.** Failed generation and evaluation records
  can be retried, while evaluation resume skips records that already
  have an evaluation result.
- **Reporting is offline.** It operates on saved experiment artifacts
  and does not invoke the generation or evaluation pipeline.

## Lessons from building it

- **Chunk size must fit the embedding model's input limit.**
  `all-MiniLM-L6-v2` has a limited input length. The original 367-word
  chunks exceeded the useful input window, so the end of each chunk
  was not represented in its embedding. Reducing chunks to 165 words
  fixed a retrieval failure involving the Transformer's feed-forward
  dimension.
- **Hybrid retrieval needs consistent text and chunk identity.** BM25
  tokenization, stored chunk text and chunk IDs must remain consistent
  so fusion can correctly identify the same chunk across retrieval
  methods.
- **Retrieval and evaluation embeddings serve different purposes.**
  The embedding model used by the RAG application is not automatically
  the right choice for RAGAS evaluation.
- **A resumable pipeline needs traceable records.** Persisting one
  result per JSONL line and carrying stable IDs across stages makes
  interrupted experiments easier to recover.

## Known limitations

- The BM25 index is in memory and process-local. Multiple API workers
  can hold stale indexes after document changes; use a single worker
  with the current design.
- The BM25 index is rebuilt in full after an upload or delete, which
  is suitable for a small collection but may become expensive as the
  corpus grows.
- PDFs are extracted as text; scanned PDFs require OCR, which is not
  currently included.
- Chroma uses a synchronous client, with blocking operations moved to
  worker threads where needed.
- The evaluation dataset is currently small (30 questions). Its
  results are useful for iterative engineering comparisons but should
  not be treated as a broad benchmark.
- RAGAS metrics depend on an LLM judge and can contain evaluation
  noise. Important findings should be checked against individual
  questions and retrieved contexts.

## Incoming

- Embedding Model Aware Chunking Implementation.
- Parent Child Chunking strategy. 
- Evaluation on 200 question golden eval set on the best model , mode configuration found from previous 30 question eval set.


## Roadmap

- Expand the evaluation dataset and add more varied documents and
  question types.
- Explore configurable chunk size and overlap.
- Add OCR support for scanned PDFs.

