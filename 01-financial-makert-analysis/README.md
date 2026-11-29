# Project 01 — Multi-Agent Financial Market Analysis

> **Executive Summary:** A foundational hierarchical multi-agent system that pairs a **quantitative financial analyst agent** (live market data & fundamentals) with a **web research agent** (real-time news & citations) under a **team coordinator** to deliver structured, source-backed equity research in real time.

---

## Table of Contents

- [Project 01 — Multi-Agent Financial Market Analysis](#project-01--multi-agent-financial-market-analysis)
  - [Table of Contents](#table-of-contents)
  - [1. Project Overview](#1-project-overview)
    - [The Business Problem](#the-business-problem)
    - [The Multi-Agent Solution](#the-multi-agent-solution)
    - [Why This Matters Beyond Finance (Commercial Intelligence Perspective)](#why-this-matters-beyond-finance-commercial-intelligence-perspective)
  - [2. System Architecture \& Agent Design (For Researchers \& Engineers)](#2-system-architecture--agent-design-for-researchers--engineers)
    - [Architectural Highlights](#architectural-highlights)
  - [3. Step-by-Step Pipeline Breakdown](#3-step-by-step-pipeline-breakdown)
    - [Stage 1 — Environment Loading \& Fail-Fast Validation](#stage-1--environment-loading--fail-fast-validation)
    - [Stage 2 — Specialist 1: `financial_agent`](#stage-2--specialist-1-financial_agent)
    - [Stage 3 — Specialist 2: `search_agent`](#stage-3--specialist-2-search_agent)
    - [Stage 4 — Coordinator: `research_team`](#stage-4--coordinator-research_team)
    - [Stage 5 — Execution Entrypoint \& Output Schema](#stage-5--execution-entrypoint--output-schema)
  - [4. Execution Flow \& Sequence Diagram](#4-execution-flow--sequence-diagram)
  - [5. Design Decisions, Prompt Guardrails \& Trade-Offs](#5-design-decisions-prompt-guardrails--trade-offs)
  - [6. How to Run](#6-how-to-run)
    - [Prerequisites](#prerequisites)
    - [Setup \& Execution](#setup--execution)
  - [7. Scope, Limitations \& Future Roadmap](#7-scope-limitations--future-roadmap)

---

## 1. Project Overview

### The Business Problem
When an analyst or decision-maker evaluates a public company—such as **Netflix (`NFLX`)**—they cannot rely on a single data source:
- **Hard numbers** (stock price, valuation ratios, analyst Buy/Hold/Sell consensus) live in structured financial databases.
- **Market context** (breaking earnings reactions, strategic announcements, macroeconomic shifts) lives in unstructured news articles across the web.

Traditional chatbots struggle here because a standalone language model either relies on **outdated training data** or **hallucinates numbers**. Asking one generalist AI to do everything at once also leads to unfocused answers.

### The Multi-Agent Solution
Instead of building one "do-it-all" AI, this project mirrors how a real-world **research desk** operates:

| Virtual Team Member | Real-World Equivalent | Core Responsibility | Data Source |
| :--- | :--- | :--- | :--- |
| **Financial Research Team** | Research Director / Editor | Understands the request, delegates subtasks, checks quality, and merges findings into one executive report. | Coordinates specialist agents |
| **Financial Agent** | Quantitative Equity Analyst | Pulls current stock figures, fundamentals, and Wall Street analyst consensus tables. | Yahoo Finance (`YFinanceTools`) |
| **Web Search Agent** | Market Intelligence Researcher | Searches the web for recent, authoritative news and attaches verifiable links/sources. | Live Web Search (`WebSearchTools`) |

### Why This Matters Beyond Finance (Commercial Intelligence Perspective)
Although this baseline project analyzes public equities, the **Coordinator–Worker architecture** transfers directly to **Retail & E-Commerce Commercial Intelligence**—for example, combining structured internal KPIs (pricing elasticity, margin, assortment performance) with unstructured external signals (competitor promotions, supplier news, consumer trends) into a single decision brief.

---

## 2. System Architecture & Agent Design (For Researchers & Engineers)

This system implements a **Hierarchical Coordinator–Worker (Supervisor) Multi-Agent Pattern** built on the **Agno** framework (`agno.agent.Agent` and `agno.team.Team`) with **Groq**-hosted inference (`openai/gpt-oss-120b`).

```mermaid
flowchart TD
    User["User Prompt (6-Part Structured Equity Query)"] --> Team["Financial Research Team (Coordinator / Supervisor)"]

    Team -->|"Delegates quantitative & fundamental subtasks"| FinAgent["Financial Agent (Specialist)"]
    Team -->|"Delegates news & live context subtasks"| SearchAgent["Web Search Agent (Specialist)"]

    FinAgent -->|"Scoped API calls"| YFin["YFinanceTools (Price, Consensus, Fundamentals)"]
    SearchAgent -->|"Live search queries"| Web["WebSearchTools (Authoritative Financial News)"]

    YFin -->|"Structured numerical facts"| FinAgent
    Web -->|"Unstructured articles + URLs"| SearchAgent

    FinAgent -->|"Markdown tables + metrics"| Team
    SearchAgent -->|"Cited news summaries"| Team

    Team -->|"Enforces fact vs. analysis separation & synthesizes report"| Output["Streamed Markdown Report"]
```

### Architectural Highlights
- **Separation of Concerns (Tool-Scope Isolation):** Rather than binding both `YFinanceTools` and `WebSearchTools` to a single monolithic agent, tool surfaces are partitioned by epistemic domain (*deterministic structured market APIs* vs. *open-ended web retrieval*). This reduces tool-selection ambiguity and prompt dilution.
- **Least-Privilege Tool Configuration:** `YFinanceTools` is explicitly scoped to three boolean flags (`enable_stock_price=True`, `enable_analyst_recommendations=True`, `enable_stock_fundamentals=True`), preventing the model from invoking irrelevant endpoints.
- **Epistemic Guardrails in Instructions:** Both the `Financial Agent` and the `Financial Research Team` explicitly enforce separating **retrieved factual data** from **model-generated analysis**, paired with mandatory source citation and tabular comparison formatting.
- **Homogeneous Low-Latency Backbone:** All three roles share `Groq(id="openai/gpt-oss-120b")`, establishing a clean, fast baseline before introducing heterogeneous model routing in later projects.

---

## 3. Step-by-Step Pipeline Breakdown

The implementation in [main.py](./main.py) is organized into five clear engineering stages:

```mermaid
flowchart LR
    S1["Stage 1: Env & Fail-Fast Key Check"] --> S2["Stage 2: Financial Agent (YFinance)"]
    S2 --> S3["Stage 3: Web Search Agent (WebSearch)"]
    S3 --> S4["Stage 4: Research Team (Coordinator)"]
    S4 --> S5["Stage 5: Structured Query & Streaming"]
```

### Stage 1 — Environment Loading & Fail-Fast Validation
- Calls `load_dotenv()` to load secrets from a local `.env` file (excluded from Git via `.gitignore`).
- Validates `os.getenv("GROQ_API_KEY")` immediately at startup and raises a `ValueError` if missing, preventing late runtime authentication failures during agent execution.

### Stage 2 — Specialist 1: `financial_agent`
- **Role:** *"Financial analyst specialized in stocks and company fundamentals."*
- **Tooling:** `YFinanceTools` restricted to stock prices, analyst recommendations, and company fundamentals.
- **Instructions:** Mandates using YFinance for financial figures, generating Markdown tables for comparisons, separating facts from commentary, and writing in English.

### Stage 3 — Specialist 2: `search_agent`
- **Role:** *"Financial news and web research specialist."*
- **Tooling:** `WebSearchTools()` for live web retrieval.
- **Instructions:** Mandates searching when current information is needed, prioritizing recent and authoritative financial sources, always citing sources, and writing in English.

### Stage 4 — Coordinator: `research_team`
- **Orchestrator:** `Team(name="Financial Research Team", members=[financial_agent, search_agent], ...)`
- **Routing Policy:** Directs financial analysis to `Financial Agent`, current news/web research to `Web Search Agent`, and **both agents** when a prompt requires hybrid quantitative + qualitative synthesis.
- **Synthesis Rules:** Enforces table usage for comparisons, full source attribution, and explicit separation of facts from analytical commentary.

### Stage 5 — Execution Entrypoint & Output Schema
- Guarded under `if __name__ == "__main__":` so the team object can be imported cleanly without side effects.
- Invokes `research_team.print_response(..., stream=True)` with a **6-point structured prompt** targeting **Netflix (`NFLX`)**:
  1. Current stock information
  2. Analyst recommendations
  3. Important financial fundamentals
  4. Recent relevant news
  5. A comparison table
  6. Sources

---

## 4. Execution Flow & Sequence Diagram

The diagram below illustrates the runtime interaction between the user, the coordinator team, the two specialist agents, and external data providers:

```mermaid
sequenceDiagram
    actor User
    participant Main as main.py
    participant Team as Financial Research Team
    participant Fin as Financial Agent
    participant YF as YFinanceTools
    participant Web as Web Search Agent
    participant Search as WebSearchTools

    Main->>Main: Load .env and validate GROQ_API_KEY
    Main->>Team: Call print_response with 6-part NFLX query

    par Quantitative Delegation
        Team->>Fin: Fetch stock price, consensus, and fundamentals
        Fin->>YF: Query NFLX market data
        YF-->>Fin: Return price, ratings, and fundamentals
        Fin-->>Team: Return tabulated metrics and factual summary
    and Qualitative Delegation
        Team->>Web: Search latest NFLX financial news
        Web->>Search: Execute web search queries
        Search-->>Web: Return recent articles and source URLs
        Web-->>Team: Return cited news digest
    end

    Team->>Team: Merge facts, tables, and sources while separating analysis
    Team-->>User: Stream unified Markdown report to terminal
```

---

## 5. Design Decisions, Prompt Guardrails & Trade-Offs

| Design Choice | Rationale | Alternative / Future Evolution |
| :--- | :--- | :--- |
| **Multi-Agent `Team` vs. Single `Agent`** | Prevents instruction bloat and tool confusion between structured APIs and open-web search. | Add a dedicated *Reviewer / Fact-Checker Agent* in more complex pipelines. |
| **Scoped `YFinanceTools` Flags** | Exposing only 3 capabilities reduces unnecessary tool calls and token overhead. | Enable options chains, SEC filings, or custom Python calculation tools when needed. |
| **Prompt-Level Epistemic Separation** | Instructing agents to separate facts from analysis reduces ungrounded claims in financial summaries. | Enforce structured output schemas (`Pydantic` `response_model`) and deterministic numeric checks. |
| **Groq (`openai/gpt-oss-120b`)** | Low-latency inference improves multi-hop tool-calling turnaround during `stream=True` execution. | Route complex synthesis to a frontier reasoning model while keeping fast workers on smaller models. |
| **Explicit 6-Item Output Contract** | Constraining the user prompt into numbered sections improves formatting consistency across runs. | Expose parameterized CLI arguments or a FastAPI endpoint for arbitrary tickers. |

---

## 6. How to Run

### Prerequisites
- Python 3.10+ (tested in this workspace with Python 3.14)
- A valid **Groq API Key**
- Python dependencies used in [main.py](./main.py):
  - `agno`
  - `python-dotenv`
  - `groq`
  - `yfinance`
  - Web search backend required by `agno.tools.websearch.WebSearchTools`

### Setup & Execution
1. **Configure your environment variable** in a `.env` file at the repository root (or inside this project folder):
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
2. **Install dependencies** in your virtual environment (core packages imported by `main.py`, plus the search backend required by `agno.tools.websearch.WebSearchTools`):
   ```bash
   pip install agno python-dotenv groq yfinance
   ```
3. **Run the pipeline** from `01-financial-makert-analysis/`:
   ```bash
   python main.py
   ```

---

## 7. Scope, Limitations & Future Roadmap

Because this is **Project 01** (the simplest baseline in the `ai-agents-lab` portfolio), several production capabilities are intentionally out of scope here and reserved for subsequent projects:
- **Stateless Execution:** No persistent session memory, caching layer, or vector database (RAG) is attached yet.
- **No Automated Evaluation:** Output accuracy and citation faithfulness are not yet scored by an automated eval suite.
- **Hardcoded Demo Prompt:** The target ticker (`NFLX`) is defined inline in `__main__` rather than accepted via CLI flags or an API layer.
- **Informational Use Only:** Outputs are AI-generated research summaries and do not constitute financial or investment advice.
