# Project 02 — Legal & Financial Assistant with RAG (NVIDIA Case Study)

> **Executive Summary:** A framework-free, hybrid **Retrieval-Augmented Generation (RAG) + Multi-Agent AI** pipeline that connects **corporate legal/regulatory disclosures** (NVIDIA's Annual Report PDF stored in LanceDB) with **live stock telemetry** (`yfinance`) and **real-time regulatory web news** (`ddgs`), synthesizing everything through a structured **4-step Chain-of-Thought** powered by `gpt-4o`.

---

## Table of Contents

1. [Project Overview (For Recruiters & Non-Technical Readers)](#1-project-overview-for-recruiters--non-technical-readers)
2. [System Architecture & Hybrid RAG Design (For Researchers & Engineers)](#2-system-architecture--hybrid-rag-design-for-researchers--engineers)
3. [Step-by-Step Pipeline Breakdown](#3-step-by-step-pipeline-breakdown)
4. [Execution Flow & Sequence Diagram](#4-execution-flow--sequence-diagram)
5. [Design Decisions, Trade-Offs & Observed Output](#5-design-decisions-trade-offs--observed-output)
6. [How to Run](#6-how-to-run)
7. [Scope, Limitations & Future Roadmap](#7-scope-limitations--future-roadmap)

---

## 1. Project Overview (For Recruiters & Non-Technical Readers)

### The Business Problem
In regulated industries like semiconductors, finance, and retail, **legal risk directly drives financial performance**. For instance, export controls, data-privacy laws, antitrust scrutiny, or intellectual-property disputes can materially alter a company's revenue and valuation.

Yet that evidence never sits in one place:
- **Official corporate disclosures** live inside dense, multi-page PDF filings (such as an Annual Report).
- **Live stock figures** live in financial market feeds.
- **Breaking regulatory developments** live on the open web.

A standard AI chatbot cannot read a large local PDF reliably without **Retrieval-Augmented Generation (RAG)**, nor can it fetch today's stock price or recent legal news on its own.

### How This Assistant Solves It
This project builds a lightweight **research pipeline from scratch in Python** that coordinates three specialized evidence gatherers before writing a single word of the final answer:

| System Component | Real-World Equivalent | Core Responsibility | Data Source |
| :--- | :--- | :--- | :--- |
| **LanceDB RAG Engine** | Corporate Legal & Filing Paralegal | Indexes NVIDIA's Annual Report PDF and retrieves the exact paragraphs relevant to regulatory risk. | Local PDF (`nvidia_report.pdf`) + LanceDB |
| **SearchAgent** | Regulatory News Researcher | Scans the web for recent legal and compliance developments. | Live Web Search (`ddgs` / DuckDuckGo) |
| **FinancialAgent** | Market Data Analyst | Pulls current company identity, industry sector, and latest closing stock price. | Yahoo Finance (`yfinance`) |
| **Reasoning Engine** | Senior Legal–Financial Strategist | Integrates all three sources step-by-step using Chain-of-Thought prompting (`gpt-4o`). | Fused context across all 3 sources |

### Why This Matters Beyond Finance (Commercial Intelligence Perspective)
In **Retail & E-Commerce Commercial Intelligence**, high-stakes decisions frequently require combining **static internal policy/contract PDFs** (supplier agreements, MAP pricing rules, compliance guidelines) with **live market telemetry** (competitor promotions, SKU margin, category price elasticity). This project demonstrates the core **Hybrid RAG + Live Tool Fusion** pattern behind those enterprise assistants.

---

## 2. System Architecture & Hybrid RAG Design (For Researchers & Engineers)

Unlike [Project 01](../01-financial-makert-analysis/README.md)—which delegated orchestration to the Agno framework—**Project 02 intentionally implements the entire RAG ingestion, vector retrieval, specialist tool wrappers, and Chain-of-Thought synthesis in pure Python**. This exposes every architectural primitive transparently without framework abstractions.

```mermaid
flowchart TD
    subgraph Ingestion["Offline / Idempotent Ingestion Pipeline"]
        PDF["nvidia_report.pdf (Annual Report)"] -->|"PyPDF2 page extraction"| RawText["Raw Document Text"]
        RawText -->|"Fixed-width chunking (2,000 chars)"| Chunks["Text Chunks"]
        Chunks -->|"OpenAI text-embedding-3-small"| Embeds["Dense Vector Embeddings"]
        Embeds -->|"Persist table: vectordb"| LanceDB["LanceDB Local Vector Store (rag/lancedb)"]
    end

    subgraph Inference["Online Hybrid Multi-Source Inference"]
        Query["User Question (Legal-Financial Relationship)"] --> WebAgent["SearchAgent (DDGS)"]
        Query --> FinAgent["FinancialAgent (yfinance)"]
        Query --> RagSearch["rag_search (text-embedding-3-small)"]

        RagSearch <-->|"Nearest-neighbor vector lookup (top_k=3)"| LanceDB
        WebAgent -->|"Top 3 regulatory web snippets"| Fusion["Chain-of-Thought Prompt Fusion (4 Steps)"]
        FinAgent -->|"Company, closing price, sector"| Fusion
        RagSearch -->|"Top 3 annual report chunks"| Fusion

        Fusion -->|"Chat completion (gpt-4o, temp=0.6)"| Answer["Structured Legal-Financial Conclusion"]
    end
```

### Architectural Highlights
- **Idempotent Vector Persistence:** At startup, the notebook checks `if "vectordb" in db.list_tables()` in `rag/lancedb`. If already created, it opens the existing table directly—eliminating redundant PDF parsing and OpenAI embedding calls across runs.
- **Embedding Space Alignment:** Both document ingestion and online retrieval (`rag_search`) use the identical embedding model (`text-embedding-3-small`), guaranteeing consistent cosine/L2 similarity matching in LanceDB.
- **Orthogonal Evidence Triangulation:** Rather than relying on a single retrieval path, the prompt explicitly fuses **static primary filings (RAG)** + **dynamic market state (`yfinance`)** + **external web news (`ddgs`)**.
- **Explicit 4-Step Chain-of-Thought (`reasoning_process`):** Forces `gpt-4o` to walk sequentially through (1) web legal context, (2) financial/market snapshot, (3) annual-report disclosures, and (4) logical synthesis, improving auditability for non-technical stakeholders.

---

## 3. Step-by-Step Pipeline Breakdown

The implementation in [main.ipynb](./main.ipynb) is structured into six clear sections (Sections 0–5):

```mermaid
flowchart LR
    S0["0. Dependencies"] --> S1["1. PDF Ingestion & LanceDB"]
    S1 --> S2["2. SearchAgent & FinancialAgent"]
    S2 --> S3["3. Semantic Search (rag_search)"]
    S3 --> S4["4. 4-Step CoT Synthesis (gpt-4o)"]
    S4 --> S5["5. End-to-End Execution"]
```

### Section 0 — Dependencies & Environment Setup
Imports `openai`, `lancedb`, `PyPDF2`, `pandas`, `yfinance`, `ddgs`, and `python-dotenv`.

### Section 1 — PDF Extraction, Chunking & LanceDB Ingestion
- Loads `OPENAI_API_KEY` via `load_dotenv()`.
- `extract_text_from_pdf(file="nvidia_report.pdf")` extracts text across all pages using `PyPDF2.PdfReader`.
- Splits text into fixed **2,000-character blocks** (`[pdf_text[i:i+2000] for i in range(0, len(pdf_text), 2000)]`).
- Embeds all chunks with `text-embedding-3-small`, packages `id`, `text`, and `embedding` into a `pandas.DataFrame`, and writes table `"vectordb"` into local directory `rag/lancedb`.

### Section 2 — Custom Specialist Agents
- **`SearchAgent`**: Wraps `DDGS().text(query, max_results=3)` to fetch recent web articles on NVIDIA's legal/regulatory environment.
- **`FinancialAgent(ticker="NVDA")`**: Wraps `yf.Ticker("NVDA")` to return a structured dictionary containing `company` (`longName`), `price` (latest daily `Close`), and `sector`.

### Section 3 — Semantic Vector Retrieval (`rag_search`)
- Embeds the retrieval query using `text-embedding-3-small`.
- Executes `table.search(embedding_query).limit(top_k).to_pandas()` (`top_k=3`) and returns the top matching text blocks from `nvidia_report.pdf`.

### Section 4 — Chain-of-Thought Reasoning Engine (`reasoning_process`)
- Builds a structured prompt containing a **4-step reasoning checklist**, `search_results`, `finance_data`, `rag_context`, and the target `question`.
- Calls `client.chat.completions.create(model="gpt-4o", ..., temperature=0.6)`.

### Section 5 — End-to-End Pipeline Execution (`__main__`)
- Connects to `rag/lancedb`, runs `SearchAgent`, `FinancialAgent`, and `rag_search`, joins the retrieved chunks, and prints the final synthesized answer.

---

## 4. Execution Flow & Sequence Diagram

The diagram below traces the runtime execution path captured in [main.ipynb](./main.ipynb):

```mermaid
sequenceDiagram
    actor User
    participant NB as main.ipynb
    participant Web as SearchAgent
    participant Fin as FinancialAgent
    participant RAG as rag_search
    participant LDB as LanceDB
    participant LLM as OpenAI gpt-4o

    User->>NB: Run legal-financial analysis query
    NB->>Web: Search Legal Aspects of Nvidia 2024
    Web-->>NB: Top 3 DuckDuckGo web results

    NB->>Fin: Collect NVDA market snapshot
    Fin-->>NB: Company name, closing price, sector

    NB->>RAG: Query Legal and financial regulation of Nvidia 2024
    RAG->>LLM: Embed query with text-embedding-3-small
    LLM-->>RAG: Query embedding vector
    RAG->>LDB: Nearest-neighbor search limit 3
    LDB-->>RAG: Top 3 annual report chunks
    RAG-->>NB: Joined RAG text context

    NB->>LLM: Send 4-step CoT prompt with all 3 evidence streams
    LLM-->>NB: Structured legal-financial synthesis
    NB-->>User: Display final answer
```

---

## 5. Design Decisions, Trade-Offs & Observed Output

### Key Engineering Trade-Offs

| Design Choice | Rationale | Trade-Off / Future Evolution |
| :--- | :--- | :--- |
| **Pure Python vs. Agent Framework** | Exposes raw embedding, vector search, and prompt-fusion mechanics without framework black boxes. | Less built-in retry/routing ergonomics than Agno or LangGraph for larger agent graphs. |
| **Local LanceDB (`rag/lancedb`)** | Zero external server setup; embedded disk persistence with native DataFrame support. | Best suited for single-node/local prototypes; scale-out apps may use managed vector DBs. |
| **Fixed 2,000-Char Chunking** | Simple, fast baseline requiring zero extra tokenizer dependencies. | No chunk overlap (`overlap=0`) can split sentences across boundaries; future projects can adopt token-aware overlapping or semantic chunking. |
| **Explicit 4-Step CoT Prompt** | Keeps `gpt-4o` grounded across all three data streams in a predictable output structure. | Uses static queries in `__main__` (`"Legal Aspects of Nvidia 2024"`) rather than LLM-driven query rewriting. |

### Observed Sample Output (From Executed Notebook)
When executed in [main.ipynb](./main.ipynb) for the question *"Is there any relation between legal aspects and the financial data of Nvidia?"*, the pipeline retrieved **3 RAG chunks** from `nvidia_report.pdf`, captured NVDA's closing price snapshot (`$138.81`, Technology sector), and produced a **4-part synthesis** detailing:
1. **Legal & Regulatory Context:** Intellectual property, export/import controls, data privacy, antitrust, anti-corruption, and environmental compliance risks surfaced from the annual report.
2. **Financial & Market Context:** NVDA's market positioning (`$138.81`, Technology sector) and sensitivity to regulatory policy shifts.
3. **Annual Report Integration (RAG):** Direct linkage between governmental compliance obligations, sustainability/governance investments, and material financial impact.
4. **Conclusion:** Concrete causal explanation of how export restrictions and privacy mandates influence operational costs, international revenue, and investor confidence.

---

## 6. How to Run

### Prerequisites
- Python 3.10+ (notebook kernel recorded with Python 3.13)
- An **OpenAI API Key** (used for both `text-embedding-3-small` and `gpt-4o`)
- Local PDF file `nvidia_report.pdf` (already included in `02-legal-assistent-with-rag/`)
- Core Python packages imported in [main.ipynb](./main.ipynb):
  - `openai`
  - `lancedb`
  - `PyPDF2`
  - `pandas`
  - `yfinance`
  - `ddgs`
  - `python-dotenv`

### Setup & Execution
1. **Add your OpenAI key** to `.env` at the repository root (or project folder):
   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```
2. **Install dependencies** in your Python environment:
   ```bash
   pip install openai lancedb PyPDF2 pandas yfinance ddgs python-dotenv
   ```
3. **Open and run [main.ipynb](./main.ipynb)** top-to-bottom in Jupyter / VS Code (note: a pre-indexed `rag/lancedb` table is already stored locally; delete `rag/lancedb` if you want to test full PDF re-ingestion from scratch).

---

## 7. Scope, Limitations & Future Roadmap

As **Project 02** in the `ai-agents-lab` portfolio, this system intentionally keeps the implementation simple while introducing persistent RAG:
- **Static Retrieval Queries:** Web search and RAG queries are defined inline in `__main__` rather than dynamically rewritten by a planner agent.
- **No Chunk Overlap or Re-Ranking:** Uses non-overlapping 2,000-character slices and raw vector top-k (`k=3`) without cross-encoder re-ranking or hybrid BM25+dense search.
- **No Automated Evaluation:** Retrieval precision/recall and faithfulness (e.g., RAGAS) are not yet benchmarked automatically.
- **Informational Use Only:** Outputs are AI-generated research syntheses and do not constitute legal or investment advice.
