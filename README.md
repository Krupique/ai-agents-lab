# AI Agents Lab

A progressive portfolio of **Agentic AI** systems. Built by a Senior Data Scientist working in Retail & E-Commerce Commercial Intelligence (pricing, assortment, and modulation), this repository explores production-oriented multi-agent architectures—starting from foundational tool-augmented teams and scaling toward more advanced reasoning, retrieval, and evaluation pipelines.

---

## Projects Index

| # | Project | Summary | Architecture Pattern | Core Stack | Docs |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Financial Market Analysis** | Baseline multi-agent equity research desk combining live Yahoo Finance fundamentals with real-time web news and source citations. | Hierarchical Coordinator–Worker (`Team` + 2 `Agent`s) | Python, Agno, Groq (`openai/gpt-oss-120b`), YFinance, WebSearch | [Project README](./01-financial-makert-analysis/README.md) |
| **02** | **Legal & Financial Assistant with RAG** | Framework-free hybrid RAG + agent pipeline correlating NVIDIA annual-report PDF disclosures with live stock metrics and regulatory web news. | Hybrid RAG + Custom Agents + 4-Step CoT | Python, OpenAI (`gpt-4o`, `text-embedding-3-small`), LanceDB, PyPDF2, YFinance, DDGS | [Project README](./02-legal-assistent-with-rag/README.md) |

> *Upcoming projects in this lab will progressively introduce deeper agentic capabilities such as stateful memory, structured outputs, domain-specific commercial intelligence workflows, and automated evaluation.*

---

## Repository Structure

```text
ai-agents-lab/
├── 01-financial-makert-analysis/   # Project 01: Foundational multi-agent equity research system
│   ├── main.py                     # Fully documented coordinator–worker implementation
│   └── README.md                   # Executive + technical deep dive with architecture diagrams
├── 02-legal-assistent-with-rag/    # Project 02: Hybrid RAG + custom legal/financial agents
│   ├── main.ipynb                  # Documented end-to-end RAG, agent & CoT notebook
│   ├── nvidia_report.pdf           # Source annual report indexed into LanceDB
│   ├── rag/lancedb/                # Local persisted vector database
│   └── README.md                   # Executive + technical deep dive with architecture diagrams
├── .env                            # Local API keys (git-ignored)
├── .gitignore
└── README.md                       # Portfolio overview & project index
```

---

## Quick Start

1. **Create a `.env` file** at the repository root with the API keys required by the project(s) you want to run:
   ```env
   GROQ_API_KEY=your_groq_api_key_here       # Project 01
   OPENAI_API_KEY=your_openai_api_key_here   # Project 02
   ```
2. **Navigate to any project folder** and follow its dedicated `README.md` for dependencies and execution steps—for example, start with [01-financial-makert-analysis](./01-financial-makert-analysis/README.md) or [02-legal-assistent-with-rag](./02-legal-assistent-with-rag/README.md).
