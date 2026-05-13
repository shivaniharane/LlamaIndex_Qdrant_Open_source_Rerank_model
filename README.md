# 🦙 Conversational RAG with LlamaIndex, Qdrant & Open-Source Reranking

> **A fully open-source conversational AI system — no paid APIs required — that reads the GPT-4 technical paper and answers multi-turn questions about it with high precision.**

---

## 📌 Table of Contents

- [What Is This Project?](#what-is-this-project)
- [Why Does This Project Exist?](#why-does-this-project-exist)
- [How This Project Differs From Previous RAG Projects](#how-this-project-differs-from-previous-rag-projects)
- [Key Concepts Explained](#key-concepts-explained)
  - [What Is LlamaIndex?](#1-what-is-llamaindex)
  - [What Is Qdrant?](#2-what-is-qdrant)
  - [What Is FastEmbed?](#3-what-is-fastembed)
  - [What Is a Cross-Encoder Reranker?](#4-what-is-a-cross-encoder-reranker)
  - [Bi-Encoder vs Cross-Encoder](#5-bi-encoder-vs-cross-encoder)
  - [What Is ChatMemoryBuffer?](#6-what-is-chatmemorybuffer)
  - [What Is Llama-3.2-3B-Instruct?](#7-what-is-llama-323b-instruct)
- [Full Project Architecture](#full-project-architecture)
- [Two-Stage Retrieval Pipeline](#two-stage-retrieval-pipeline)
- [Step-by-Step Code Walkthrough](#step-by-step-code-walkthrough)
- [Query Engine vs Chat Engine](#query-engine-vs-chat-engine)
- [All Models Used](#all-models-used)
- [Tools & Libraries](#tools--libraries)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Glossary for Beginners](#glossary-for-beginners)

---

## What Is This Project?

This notebook builds a **fully open-source conversational RAG chatbot** that:

- Downloads the **GPT-4 technical report PDF** as its knowledge base
- Chunks and embeds it using a **free open-source embedding model** (BAAI/bge-small-en-v1.5)
- Stores the embeddings in **Qdrant**, a high-performance vector database
- Retrieves the most relevant chunks using a **two-stage pipeline**: vector search → cross-encoder reranking
- Generates answers using **Meta's Llama-3.2-3B-Instruct**, a free open-source LLM
- Supports **multi-turn conversations** with a built-in memory buffer

Every single component — the embedding model, the LLM, the reranker — is **free and open-source**. No Cohere, no OpenAI, no paid API keys.

---

## Why Does This Project Exist?

### Problem 1: Cost of Paid APIs

Most RAG tutorials use OpenAI or Cohere APIs. Every query costs money. In production, this adds up fast. This project shows how to build the **exact same quality system** using free, locally-run models.

### Problem 2: Imprecise Retrieval

Standard vector search retrieves the top-K chunks by mathematical similarity — fast, but imprecise. A cross-encoder reranker then scores each chunk against the actual query in a much smarter way, dramatically improving the quality of context passed to the LLM.

### Problem 3: Stateless Q&A

A basic query engine answers one question at a time. This project adds a **chat engine with memory**, enabling conversations like:

```
User: "Give me the abstract of the GPT-4 paper."
AI:   "GPT-4 is a large multimodal model..."

User: "Add more points on comparison with GPT-3."
AI:   "Building on what I mentioned, GPT-4 also..."  ← remembers context ✅

User: "Summarize all these into points."
AI:   "Here's a summary of everything discussed..."  ← remembers full conversation ✅
```

---

## How This Project Differs From Previous RAG Projects

| Feature | Previous Projects | This Project |
|---|---|---|
| **Framework** | LangChain | LlamaIndex |
| **Vector DB** | ChromaDB (local) | Qdrant (in-memory / server) |
| **Embedding Model** | Cohere API (paid) | BAAI/bge-small-en-v1.5 (free, local) |
| **LLM** | Cohere Command-R (paid API) | Llama-3.2-3B-Instruct (free, local) |
| **Reranker** | Cohere Rerank (paid API) | ms-marco-MiniLM-L-2-v2 (free, local) |
| **Reranker Type** | Bi-encoder based | Cross-encoder (more accurate) |
| **Memory** | RunnableWithMessageHistory | ChatMemoryBuffer |
| **API Keys Needed** | Yes (Cohere) | Only HuggingFace (for gated model) |
| **Cost** | Per-query API charges | Completely free after setup |

---

## Key Concepts Explained

### 1. What Is LlamaIndex?

LlamaIndex is a **data framework for LLM applications**. Where LangChain is a general-purpose chain-building toolkit, LlamaIndex is specialized for **indexing, retrieving, and querying data with LLMs**.

```
┌──────────────────────────────────────────────────────────────────┐
│              LlamaIndex vs LangChain                             │
│                                                                  │
│  LangChain:                                                      │
│  ┌──────────────────────────────────────────────────┐            │
│  │  General-purpose: agents, chains, tools,         │            │
│  │  memory, parsers, retrievers, prompts...          │            │
│  │  Good for: complex multi-step workflows           │            │
│  └──────────────────────────────────────────────────┘            │
│                                                                  │
│  LlamaIndex:                                                     │
│  ┌──────────────────────────────────────────────────┐            │
│  │  Specialized for: loading, indexing, querying    │            │
│  │  data from PDFs, databases, APIs, etc.           │            │
│  │  Good for: document Q&A, knowledge bases,        │            │
│  │  structured data retrieval                       │            │
│  └──────────────────────────────────────────────────┘            │
│                                                                  │
│  Both can build RAG — LlamaIndex needs less boilerplate          │
│  for document-heavy applications                                 │
└──────────────────────────────────────────────────────────────────┘
```

LlamaIndex has built-in concepts like:
- **`SimpleDirectoryReader`** — load any file type from a folder automatically
- **`VectorStoreIndex`** — index documents into a vector store in one line
- **`query_engine`** — a ready-to-use retrieval + answer pipeline
- **`chat_engine`** — a ready-to-use multi-turn conversation pipeline

---

### 2. What Is Qdrant?

Qdrant is a **vector database** built specifically for high-performance similarity search at scale. It stores your text embeddings (vectors) and retrieves the most similar ones given a query vector.

```
┌──────────────────────────────────────────────────────────────────┐
│               QDRANT vs ChromaDB                                 │
│                                                                  │
│  ChromaDB (used in previous projects):                           │
│  ✅ Very easy to set up                                           │
│  ✅ Great for learning and prototyping                            │
│  ⚠️  Limited scalability                                         │
│  ⚠️  Fewer production features                                   │
│                                                                  │
│  Qdrant (used in this project):                                  │
│  ✅ Production-grade, handles millions of vectors                 │
│  ✅ Supports filtering, payloads, named collections              │
│  ✅ Can run in-memory, locally (Docker), or on Qdrant Cloud      │
│  ✅ Built in Rust — extremely fast                               │
│  ✅ REST + gRPC APIs for integration                             │
└──────────────────────────────────────────────────────────────────┘
```

In this project, Qdrant runs **in-memory** (`location=":memory:"`), meaning it doesn't need a separate server — it lives inside your Python process. For production, you'd point it to a Qdrant server URL.

---

### 3. What Is FastEmbed?

FastEmbed is a lightweight library by Qdrant that runs embedding models using **ONNX runtime** instead of PyTorch.

```
┌──────────────────────────────────────────────────────────────────┐
│              FASTEMBED vs REGULAR PYTORCH EMBEDDINGS             │
│                                                                  │
│  Regular PyTorch Embedding:                                      │
│  Text → Load full PyTorch model → Tokenize → Forward pass        │
│       → Embedding                                                │
│  ⚠️  Heavy: loads full model into GPU/CPU memory                 │
│  ⚠️  Slow startup time                                           │
│                                                                  │
│  FastEmbed (ONNX):                                               │
│  Text → Load optimized ONNX model → Tokenize → Forward pass      │
│       → Embedding                                                │
│  ✅  Lightweight: ONNX models are smaller and faster             │
│  ✅  No GPU required — runs efficiently on CPU                   │
│  ✅  Faster startup and inference                                │
│  ✅  Same quality embeddings                                     │
└──────────────────────────────────────────────────────────────────┘
```

ONNX (Open Neural Network Exchange) is a standardized model format that is optimized for inference — making predictions faster than running the original PyTorch model.

---

### 4. What Is a Cross-Encoder Reranker?

A **cross-encoder** is a model that takes a **query AND a document together** as input, reads them jointly, and outputs a single relevance score. This is more accurate than a bi-encoder (used in standard vector search) because it can see both texts simultaneously.

```
┌──────────────────────────────────────────────────────────────────┐
│              HOW CROSS-ENCODER RERANKING WORKS                   │
│                                                                  │
│  Query: "What differentiates GPT-4 from GPT-3?"                  │
│                                                                  │
│  Step 1: Vector search retrieves top-10 chunks                   │
│  ┌───────────────────────────────────────────────┐               │
│  │  Chunk 1: about GPT-4 capabilities            │               │
│  │  Chunk 2: about training methodology          │               │
│  │  Chunk 3: about GPT-3 benchmarks              │               │
│  │  Chunk 4: about safety testing                │               │
│  │  ...up to Chunk 10                            │               │
│  └───────────────────────────────────────────────┘               │
│                       │                                          │
│                       ▼                                          │
│  Step 2: Cross-encoder reads EACH chunk WITH the query           │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  Input:  [CLS] query [SEP] chunk_1 [SEP]  → score: 0.91   │  │
│  │  Input:  [CLS] query [SEP] chunk_2 [SEP]  → score: 0.43   │  │
│  │  Input:  [CLS] query [SEP] chunk_3 [SEP]  → score: 0.87   │  │
│  │  Input:  [CLS] query [SEP] chunk_4 [SEP]  → score: 0.35   │  │
│  │  ...                                                       │  │
│  └────────────────────────────────────────────────────────────┘  │
│                       │                                          │
│                       ▼                                          │
│  Step 3: Keep top-3 by cross-encoder score                       │
│  ┌───────────────────────────────────────────────┐               │
│  │  Rank 1: Chunk 1 (score: 0.91) ✅             │               │
│  │  Rank 2: Chunk 3 (score: 0.87) ✅             │               │
│  │  Rank 3: Chunk 7 (score: 0.79) ✅             │               │
│  └───────────────────────────────────────────────┘               │
│                       │                                          │
│                       ▼                                          │
│       Only these 3 most relevant chunks go to the LLM            │
└──────────────────────────────────────────────────────────────────┘
```

---

### 5. Bi-Encoder vs Cross-Encoder

This is one of the most important distinctions in modern search systems:

```
┌──────────────────────────────────────────────────────────────────┐
│              BI-ENCODER (Standard Vector Search)                 │
│                                                                  │
│  Query  ──► Encoder ──► Query Vector  ─┐                         │
│                                        ├──► Cosine Similarity    │
│  Doc    ──► Encoder ──► Doc Vector   ──┘                         │
│                                                                  │
│  ✅ Very fast — doc vectors are pre-computed and stored          │
│  ✅ Scales to millions of documents                              │
│  ⚠️  Query and doc encoded SEPARATELY — can miss nuance          │
│  ⚠️  Less precise relevance judgment                             │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│              CROSS-ENCODER (Reranker)                            │
│                                                                  │
│  [Query + Doc together] ──► Encoder ──► Single relevance score  │
│                                                                  │
│  ✅ Much more accurate — sees full context of both texts         │
│  ✅ Can understand subtle relationships between query and doc    │
│  ⚠️  Slow — cannot pre-compute, must run for every query-doc    │
│      pair at query time                                          │
│  ⚠️  Cannot scale to millions of docs                           │
└──────────────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────────────┐
│              BEST OF BOTH: TWO-STAGE PIPELINE                    │
│                                                                  │
│  Stage 1: Bi-Encoder (fast)                                      │
│  Search millions of docs → return top-10 candidates             │
│           │                                                      │
│           ▼                                                      │
│  Stage 2: Cross-Encoder (accurate)                               │
│  Re-score only the 10 candidates → return top-3                 │
│                                                                  │
│  ✅ Fast enough for real-time use                                │
│  ✅ Accurate enough for high-quality answers                     │
└──────────────────────────────────────────────────────────────────┘
```

---

### 6. What Is ChatMemoryBuffer?

`ChatMemoryBuffer` is LlamaIndex's built-in memory component for the chat engine. It stores the conversation history as a rolling buffer, capped by a **token limit**.

```
┌──────────────────────────────────────────────────────────────────┐
│              CHATMEMORYBUFFER EXPLAINED                          │
│                                                                  │
│  token_limit = 4000                                              │
│                                                                  │
│  Turn 1:  Q: "Give me the abstract..."    (50 tokens)            │
│           A: "GPT-4 is a large..."       (200 tokens)            │
│           Buffer: 250 tokens used ░░░░░░░░░░░░░░░░░░░░░░░░      │
│                                                                  │
│  Turn 2:  Q: "Add more on GPT-3..."      (30 tokens)             │
│           A: "Building on the above..."  (180 tokens)            │
│           Buffer: 460 tokens used ░░░░░░░░░░░░░░░░░░░░░░░░      │
│                                                                  │
│  ...                                                             │
│                                                                  │
│  When buffer approaches 4000 tokens:                             │
│  → Oldest messages are dropped to make room for new ones         │
│  → Recent context is always preserved                            │
│  → LLM never gets an oversized prompt                            │
│                                                                  │
│  (vs RunnableWithMessageHistory in LangChain:                    │
│   that grows unbounded unless you manually trim it)              │
└──────────────────────────────────────────────────────────────────┘
```

---

### 7. What Is Llama-3.2-3B-Instruct?

This is Meta's open-source instruction-following language model, free to download and run locally.

```
┌──────────────────────────────────────────────────────────────────┐
│              LLAMA-3.2-3B-INSTRUCT AT A GLANCE                   │
│                                                                  │
│  Developer:      Meta AI                                         │
│  Parameters:     3 Billion  (smaller = faster to run)            │
│  Type:           Instruction-tuned (follows prompts/commands)    │
│  Context Window: 128K tokens (can read very long documents)      │
│  License:        Meta Llama 3.2 Community License (free)         │
│  Access:         Gated — requires HuggingFace account + approval │
│                                                                  │
│  "Instruct" means it was fine-tuned to follow instructions,      │
│  not just predict the next token. Makes it behave like a         │
│  helpful assistant rather than a raw text predictor.             │
│                                                                  │
│  Why 3B and not a bigger model?                                  │
│  → Runs on free Colab T4 GPU (16GB VRAM)                         │
│  → Fast enough for interactive use                               │
│  → Good quality for document Q&A tasks                          │
└──────────────────────────────────────────────────────────────────┘
```

---

## Full Project Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                    FULL SYSTEM ARCHITECTURE                          │
│                                                                      │
│  ╔══════════════════════════════════════════════════════════════╗    │
│  ║               SETUP PHASE  (run once)                        ║    │
│  ║                                                              ║    │
│  ║  GPT-4 Paper PDF                                             ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  SimpleDirectoryReader                                       ║    │
│  ║  (auto-parses PDF → text nodes)                              ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Chunking (chunk_size=1024 tokens)                           ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  FastEmbedEmbedding                                          ║    │
│  ║  (BAAI/bge-small-en-v1.5 via ONNX)                           ║    │
│  ║  Text chunks → 384-dim vectors                               ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Qdrant (in-memory)                                          ║    │
│  ║  Collection: "gpt4_paper"                                    ║    │
│  ║  Stores: vector + original text + metadata                   ║    │
│  ╚══════════════════════════════════════════════════════════════╝    │
│                                                                      │
│  ╔══════════════════════════════════════════════════════════════╗    │
│  ║             QUERY ENGINE (single-turn Q&A)                   ║    │
│  ║                                                              ║    │
│  ║  User Question                                               ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  FastEmbed → query vector                                    ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Qdrant similarity search → top-10 chunks                    ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  SentenceTransformerRerank                                   ║    │
│  ║  (ms-marco-MiniLM-L-2-v2 cross-encoder)                      ║    │
│  ║  Re-scores all 10 → keeps top-3                              ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Llama-3.2-3B-Instruct                                       ║    │
│  ║  Reads top-3 chunks → generates answer                       ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Final Answer                                                ║    │
│  ╚══════════════════════════════════════════════════════════════╝    │
│                                                                      │
│  ╔══════════════════════════════════════════════════════════════╗    │
│  ║              CHAT ENGINE (multi-turn conversation)           ║    │
│  ║                                                              ║    │
│  ║  User Message + ChatMemoryBuffer (past turns)                ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Context retrieval from Qdrant index                         ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Llama-3.2-3B-Instruct                                       ║    │
│  ║  (sees memory + retrieved context + new message)             ║    │
│  ║       │                                                      ║    │
│  ║       ▼                                                      ║    │
│  ║  Answer appended to ChatMemoryBuffer automatically           ║    │
│  ╚══════════════════════════════════════════════════════════════╝    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Two-Stage Retrieval Pipeline

```
┌──────────────────────────────────────────────────────────────────────┐
│                  TWO-STAGE RETRIEVAL IN DETAIL                       │
│                                                                      │
│                    User Query                                        │
│                        │                                            │
│                        ▼                                            │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  STAGE 1: BI-ENCODER SEARCH (Qdrant)                        │    │
│  │                                                             │    │
│  │  similarity_top_k = 10                                      │    │
│  │                                                             │    │
│  │  Query ──► FastEmbed ──► query vector                       │    │
│  │                                │                            │    │
│  │                                ▼                            │    │
│  │  Qdrant collection (all chunks pre-vectorized)              │    │
│  │                                │                            │    │
│  │                                ▼                            │    │
│  │  Returns 10 most similar chunks by cosine distance          │    │
│  │  Fast: O(log n) with HNSW index                             │    │
│  └─────────────────────────┬───────────────────────────────────┘    │
│                            │  10 candidate chunks                   │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  STAGE 2: CROSS-ENCODER RERANKING                           │    │
│  │                                                             │    │
│  │  top_n = 3                                                  │    │
│  │  model: ms-marco-MiniLM-L-2-v2                              │    │
│  │                                                             │    │
│  │  For each of the 10 chunks:                                 │    │
│  │  [Query + Chunk] ──► Cross-encoder ──► relevance score      │    │
│  │                                                             │    │
│  │  Sort by score, keep top-3                                  │    │
│  │  Precise: reads query AND doc together                      │    │
│  └─────────────────────────┬───────────────────────────────────┘    │
│                            │  3 most relevant chunks                │
│                            ▼                                        │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  Llama-3.2-3B-Instruct                                      │    │
│  │  Reads 3 chunks as context → generates final answer         │    │
│  └─────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Step-by-Step Code Walkthrough

### Step 1 — Embedding Model Setup

```python
embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.embed_model = embed_model
Settings.chunk_size = 1024
```

`Settings` is LlamaIndex's **global configuration object**. Setting `Settings.embed_model` and `Settings.chunk_size` here means every part of the pipeline — indexing and querying — automatically uses these values without needing to pass them explicitly.

`chunk_size=1024` means each document chunk can be up to 1024 tokens (~750 words). Larger than the 2048 *characters* used in previous projects — token-based chunking is more precise.

---

### Step 2 — System Prompt & Query Wrapper

```python
system_prompt = (
    "You are an intelligent AI assistant that generates brief, "
    "clear and concise responses to user queries based on the context provided."
)

query_wrapper_prompt = PromptTemplate("<|USER|>{query_str}<|ASSISTANT|>")
```

`system_prompt` — sets the AI's persona and behavior. This is injected at the beginning of every conversation.

`query_wrapper_prompt` — wraps every user query in the special format that Llama-3 expects. The `<|USER|>` and `<|ASSISTANT|>` tokens are Llama-3's **chat template tokens** — they tell the model where user input starts and where the AI's response should begin.

```
Final prompt structure sent to LLM:

[System Prompt]
You are an intelligent AI assistant...

[Chat history from memory]
<|USER|>Previous question<|ASSISTANT|>Previous answer...

[Current question]
<|USER|>What differentiates GPT-4 from GPT-3?<|ASSISTANT|>
```

---

### Step 3 — HuggingFace Authentication

```python
from huggingface_hub import login
login(userdata.get("hf_token"))
```

Meta's Llama-3 models are **gated** — you must:
1. Create a HuggingFace account
2. Request access at [huggingface.co/meta-llama](https://huggingface.co/meta-llama)
3. Wait for approval (usually instant)
4. Generate an access token and store it as `hf_token` in Colab Secrets

---

### Step 4 — Loading the LLM

```python
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
stopping_ids = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>"),
]
```

**Stopping IDs** tell the model *when to stop generating text*. Without them, the model might keep generating text beyond the answer:

- `eos_token_id` — the standard end-of-sequence token
- `<|eot_id|>` — Llama-3's specific end-of-turn token (signals the AI's turn is done)

```python
llm = HuggingFaceLLM(
    context_window=4096,        # max tokens the LLM reads (context + answer)
    max_new_tokens=2048,        # max tokens the LLM generates as answer
    generate_kwargs={
        "temperature": 0.2,     # slight creativity, mostly deterministic
        "do_sample": False       # greedy decoding — no random sampling
    },
    device_map="auto",          # automatically use GPU if available
    model_kwargs={"dtype": torch.float16},  # use half precision to save memory
    ...
)
```

`device_map="auto"` is a HuggingFace feature that intelligently distributes model layers across available GPU and CPU memory — essential for running a 3B model on a free Colab GPU.

`torch.float16` — halves the memory footprint. A 3B model in float32 needs ~12GB VRAM; in float16 it needs ~6GB, fitting comfortably on the free T4 GPU.

---

### Step 5 — Document Loading & Indexing

```python
documents = SimpleDirectoryReader("Data").load_data()
```

`SimpleDirectoryReader` auto-detects the file type (PDF, DOCX, TXT, etc.) and extracts text. It returns a list of `Document` objects, one per page or file.

```python
client = QdrantClient(location=":memory:")
vector_store = QdrantVectorStore(client=client, collection_name="gpt4_paper")
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=storage_context)
```

This chain of four lines does a lot:

| Line | What it does |
|---|---|
| `QdrantClient(":memory:")` | Creates an in-memory Qdrant database (no file saved to disk) |
| `QdrantVectorStore(...)` | Creates a named collection inside Qdrant to store this document's vectors |
| `StorageContext.from_defaults(...)` | Wraps the vector store in LlamaIndex's storage abstraction |
| `VectorStoreIndex.from_documents(...)` | Chunks all documents, embeds each chunk, stores in Qdrant — all in one call |

---

### Step 6 — Query Engine with Reranker

```python
reranker = SentenceTransformerRerank(
    model="cross-encoder/ms-marco-MiniLM-L-2-v2",
    top_n=3,
)

query_engine = index.as_query_engine(
    similarity_top_k=10,
    node_postprocessors=[reranker],
)
```

`node_postprocessors` is a list of **post-processing steps** applied after retrieval, before the LLM. Here, the only postprocessor is the reranker — it receives all 10 retrieved chunks, re-scores them, and passes only 3 to the LLM.

**`ms-marco-MiniLM-L-2-v2`** — a cross-encoder fine-tuned on the MS MARCO passage ranking dataset (100K+ real search queries with relevance labels). It's small, fast, and very effective for reranking.

---

### Step 7 — Chat Engine with Memory

```python
memory = ChatMemoryBuffer.from_defaults(token_limit=4000)

chat_engine = index.as_chat_engine(
    chat_mode="context",
    memory=memory,
    system_prompt="You are an AI assistant..."
)
```

`chat_mode="context"` means the chat engine:
1. Retrieves relevant context from the index for each message
2. Combines it with the chat history from `memory`
3. Sends everything to the LLM

```python
# Turn 1 — asks for the abstract
response = chat_engine.chat("Give the abstract of the GPT-4 introduction paper within 5 sentences")

# Turn 2 — follow-up (memory preserves Turn 1)
response = chat_engine.chat("Add more points on comparison with GPT-3")

# Turn 3 — summarize everything discussed (memory preserves Turns 1 & 2)
response = chat_engine.chat("Summarize all these into points")
```

---

## Query Engine vs Chat Engine

| Feature | `query_engine` | `chat_engine` |
|---|---|---|
| **Memory** | None — stateless | Yes — `ChatMemoryBuffer` |
| **Best for** | Single precise questions | Multi-turn conversations |
| **Reranker support** | Yes (via `node_postprocessors`) | Built-in context mode |
| **Use case** | "What is GPT-4's context window?" | "Tell me about X... now compare... now summarize" |

---

## All Models Used

| Model | Hosted On | Type | Purpose |
|---|---|---|---|
| `BAAI/bge-small-en-v1.5` | HuggingFace | Bi-encoder embedding | Convert text chunks & queries to vectors |
| `meta-llama/Llama-3.2-3B-Instruct` | HuggingFace (gated) | Causal LLM | Generate final answers |
| `cross-encoder/ms-marco-MiniLM-L-2-v2` | HuggingFace | Cross-encoder reranker | Re-score retrieved chunks by relevance |

All three run **locally on your Colab GPU** — no external API calls during inference.

---

## Tools & Libraries

### Framework & Orchestration

| Library | Purpose |
|---|---|
| `llama-index-core` | Core LlamaIndex framework — indexing, retrieval, query/chat engines |
| `llama-index-cli` | Command-line utilities for LlamaIndex |

### LLM Integration

| Library | Purpose |
|---|---|
| `llama-index-llms-huggingface` | LlamaIndex adapter for loading and running HuggingFace LLMs |
| `transformers` | HuggingFace library for loading tokenizers and LLM model weights |
| `accelerate` | HuggingFace library enabling `device_map="auto"` and mixed-precision training |

### Embedding

| Library | Purpose |
|---|---|
| `llama-index-embeddings-fastembed` | LlamaIndex adapter for FastEmbed |
| `fastembed` | Lightweight ONNX-based embedding inference library by Qdrant |

### Vector Storage

| Library | Purpose |
|---|---|
| `llama-index-vector-stores-qdrant` | LlamaIndex adapter for Qdrant vector store |
| `qdrant-client` | Python client for Qdrant — manages collections, inserts, searches |

### Reranking

| Library | Purpose |
|---|---|
| `sentence-transformers` | Hosts and runs the cross-encoder reranker model |

### Utilities

| Library | Purpose |
|---|---|
| `einops` | Tensor operation utilities required by some transformer architectures |
| `jedi` | Python auto-completion (Colab quality-of-life improvement) |
| `tenacity` | Retry logic for network requests (required version: `>=9.0.0,<10.0.0`) |
| `torch` | PyTorch — deep learning backend for running the LLM locally |

---

## Setup & Installation

### Prerequisites

- **Google Colab with GPU** — mandatory for running Llama-3.2-3B locally
  - Runtime → Change runtime type → Hardware accelerator → **GPU (T4)**
- **HuggingFace account** with access to `meta-llama/Llama-3.2-3B-Instruct`
- **HuggingFace access token** stored as `hf_token` in Colab Secrets

### Step 1 — Request Llama-3 Access

1. Go to [https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
2. Click **"Access repository"** and fill out Meta's form
3. Approval is usually near-instant

### Step 2 — Create a HuggingFace Token

1. Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Create a new token with **Read** permissions
3. Copy the token

### Step 3 — Add Token to Colab Secrets

1. Click the 🔑 **Secrets** icon in the left sidebar
2. Add:
   - **Name:** `hf_token`
   - **Value:** your HuggingFace token

### Step 4 — Install Dependencies

```bash
!pip install -q \
  accelerate einops sentence-transformers transformers qdrant-client \
  llama-index llama-index-cli llama-index-core \
  llama-index-embeddings-fastembed \
  llama-index-llms-huggingface \
  llama-index-vector-stores-qdrant fastembed \
  jedi "tenacity>=9.0.0,<10.0.0"
```

---

## How to Run

### Run Top to Bottom

All cells are designed to run sequentially. The notebook will:
1. Install all dependencies
2. Download the GPT-4 PDF
3. Load and configure all models
4. Index the PDF into Qdrant
5. Run a single-turn query with reranking
6. Run a 3-turn multi-turn conversation with memory

### Try Your Own Queries

**Single-turn (query engine):**
```python
response = query_engine.query("Your question about GPT-4 here")
print(response)
```

**Multi-turn (chat engine):**
```python
response = chat_engine.chat("First question")
print(response.response)

response = chat_engine.chat("Follow-up question referring to the above")
print(response.response)
```

### Use Your Own PDF

```python
# Place your PDF in the Data/ folder and re-run from Step 5
os.makedirs("Data", exist_ok=True)
# Upload your PDF to Data/ in Colab, then:
documents = SimpleDirectoryReader("Data").load_data()
```

### Persist Qdrant to Disk (optional)

Replace the in-memory client with a local path to save the index between sessions:

```python
# Instead of:
client = QdrantClient(location=":memory:")

# Use:
client = QdrantClient(path="./qdrant_storage")
```

---

## Glossary for Beginners

| Term | Plain English Explanation |
|---|---|
| **LlamaIndex** | A Python framework specialized for building document Q&A and RAG applications |
| **Qdrant** | A production-grade vector database that stores embeddings and performs similarity search |
| **FastEmbed** | A library that runs embedding models using optimized ONNX format — fast, no GPU needed |
| **ONNX** | A standardized model format optimized for inference speed, used by FastEmbed |
| **BAAI/bge-small-en-v1.5** | A compact, high-quality open-source English embedding model by Beijing Academy of AI |
| **Llama-3.2-3B-Instruct** | Meta's free, open-source 3 billion parameter instruction-following language model |
| **Gated Model** | A model that requires HuggingFace account approval before downloading |
| **Cross-Encoder** | A model that reads query and document *together* to score their relevance — more accurate than bi-encoder |
| **Bi-Encoder** | Two separate encoders for query and document — faster but less precise than cross-encoder |
| **ms-marco-MiniLM-L-2-v2** | A small but powerful cross-encoder reranker trained on Microsoft's MARCO search dataset |
| **Two-Stage Retrieval** | First retrieve N candidates fast (bi-encoder), then rerank to top-K precisely (cross-encoder) |
| **SimpleDirectoryReader** | LlamaIndex utility that auto-reads any file type (PDF, DOCX, TXT) from a folder |
| **VectorStoreIndex** | LlamaIndex's main index class — chunks docs, embeds them, and stores in a vector DB |
| **StorageContext** | LlamaIndex wrapper that tells the index which vector store, document store, etc. to use |
| **Settings** | LlamaIndex's global config — set LLM and embedding model once, applies everywhere |
| **node_postprocessors** | A list of steps applied to retrieved chunks before passing them to the LLM |
| **SentenceTransformerRerank** | LlamaIndex's built-in reranker that wraps any cross-encoder from sentence-transformers |
| **ChatMemoryBuffer** | LlamaIndex's token-capped memory buffer for multi-turn conversations |
| **chat_mode="context"** | Chat engine mode that retrieves relevant context from the index for every message |
| **stopping_ids** | Token IDs that tell the LLM to stop generating text (end of turn / end of sequence) |
| **device_map="auto"** | HuggingFace feature that spreads model layers across GPU and CPU automatically |
| **torch.float16** | Half-precision floating point — halves VRAM usage, enabling larger models on smaller GPUs |
| **context_window** | Max tokens the LLM can read at once (context + generated answer combined) |
| **max_new_tokens** | Max tokens the LLM is allowed to generate in its response |
| **Collection** | A named group of vectors in Qdrant — like a table in a regular database |
| **HNSW** | Hierarchical Navigable Small World — the graph-based index Qdrant uses for fast approximate nearest-neighbor search |
