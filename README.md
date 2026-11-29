# AI Agents Lab

A progressive portfolio of **Agentic AI** systems. Built by a Senior Data Scientist working in Retail & E-Commerce Commercial Intelligence (pricing, assortment, and modulation), this repository explores production-oriented multi-agent architectures—starting from foundational tool-augmented teams and scaling toward more advanced reasoning, retrieval, and evaluation pipelines.

---

## Projects Index

| # | Project | Summary | Architecture Pattern | Core Stack | Docs |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Financial Market Analysis** | Baseline multi-agent equity research desk combining live Yahoo Finance fundamentals with real-time web news and source citations. | Hierarchical Coordinator–Worker (`Team` + 2 `Agent`s) | Python, Agno, Groq (`openai/gpt-oss-120b`), YFinance, WebSearch | [Project README](./01-financial-makert-analysis/README.md) |

> *Upcoming projects in this lab will progressively introduce deeper agentic capabilities such as RAG/memory, structured outputs, domain-specific commercial intelligence workflows, and automated evaluation.*

---

## Repository Structure

```text
ai-agents-lab/
├── 01-financial-makert-analysis/   # Project 01: Foundational multi-agent equity research system
│   ├── main.py                     # Fully documented coordinator–worker implementation
│   └── README.md                   # Executive + technical deep dive with architecture diagrams
├── .env                            # Local API keys (git-ignored)
├── .gitignore
└── README.md                       # Portfolio overview & project index
```

---

## Quick Start

1. **Create a `.env` file** at the repository root with your API credentials:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```
2. **Navigate to any project folder** and follow its dedicated `README.md` for dependencies and execution steps—for example, start with [01-financial-makert-analysis](./01-financial-makert-analysis/README.md).
