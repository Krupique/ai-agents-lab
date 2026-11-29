"""
Financial Market Analysis — Multi-Agent Research System (Project 01)
===================================================================

This module implements a foundational hierarchical multi-agent workflow using
the Agno framework and Groq-hosted LLM inference (`openai/gpt-oss-120b`).

Architecture Overview (Coordinator–Worker Pattern):
---------------------------------------------------
1. Financial Agent (Specialist): Queries structured market data via YFinance
   (stock prices, analyst recommendations, and company fundamentals).
2. Web Search Agent (Specialist): Retrieves unstructured, real-time financial
   news and commentary from the web with source attribution.
3. Financial Research Team (Coordinator): Routes subtasks to the appropriate
   specialist(s), enforces separation between factual data and analytical
   commentary, and synthesizes a unified Markdown report.

Usage:
------
    Ensure `GROQ_API_KEY` is defined in a `.env` file at the project/repo root,
    then execute:
        python main.py
"""

import os

from dotenv import load_dotenv

from agno.agent import Agent
from agno.team import Team
from agno.models.groq import Groq
from agno.tools.websearch import WebSearchTools
from agno.tools.yfinance import YFinanceTools


# =============================================================================
# 1. Environment & Credential Validation
# =============================================================================
# Load environment variables from a local `.env` file so API credentials are
# kept outside source control (see `.gitignore`).
load_dotenv()

print("[INFO] Environment variables loaded.")

# Fail-fast guard: verify that the Groq API key is available before initializing
# any LLM-backed agents, preventing cryptic authentication errors mid-run.
if not os.getenv("GROQ_API_KEY"):
    raise ValueError(
        "GROQ_API_KEY was not found. "
        "Add it to your .env file."
    )


# =============================================================================
# 2. Specialist Agent 1: Quantitative & Fundamental Financial Analyst
# =============================================================================
# This agent focuses exclusively on structured financial metrics. Scoping its
# toolset to specific YFinance endpoints minimizes tool-calling ambiguity and
# grounds numerical outputs in verifiable market data rather than LLM memory.
financial_agent = Agent(
    name="Financial Agent",
    role="Financial analyst specialized in stocks and company fundamentals.",

    # Inference backend: Groq provides low-latency execution for open-weight
    # large reasoning models (`openai/gpt-oss-120b`).
    model=Groq(
        id="openai/gpt-oss-120b"
    ),

    # Least-privilege tool configuration: enable only the three data surfaces
    # required for equity research (price, analyst consensus, fundamentals).
    tools=[
        YFinanceTools(
            enable_stock_price=True,
            enable_analyst_recommendations=True,
            enable_stock_fundamentals=True,
        )
    ],

    # Behavioral and epistemic guardrails:
    # - Enforce tool grounding whenever financial figures are needed.
    # - Require tabular formatting for multi-metric comparisons.
    # - Separate raw retrieved facts from model-generated interpretation.
    instructions=[
        "Analyze companies and stocks from a financial perspective.",
        "Use YFinance whenever financial data is required.",
        "Generate tables when comparing financial information.",
        "Clearly distinguish facts from your own analysis.",
        "Generate the final answer in English.",
    ],

    markdown=True,
)


# =============================================================================
# 3. Specialist Agent 2: Real-Time Financial News & Web Researcher
# =============================================================================
# Financial ratios alone miss breaking catalysts (earnings reactions, guidance
# changes, M&A, macro news). This agent complements YFinance by retrieving
# live, unstructured web context and enforcing source citations.
search_agent = Agent(
    name="Web Search Agent",
    role="Financial news and web research specialist.",

    model=Groq(
        id="openai/gpt-oss-120b"
    ),

    tools=[
        WebSearchTools()
    ],

    # Guardrails focused on recency, authority, and traceability (citations).
    instructions=[
        "Search the web whenever current information is required.",
        "Always provide the sources used.",
        "Prefer reliable and authoritative sources.",
        "Prioritize recent financial news.",
        "Generate the final answer in English.",
    ],

    markdown=True,
)


# =============================================================================
# 4. Coordinator: Financial Research Team
# =============================================================================
# The `Team` acts as an orchestrator/supervisor over the two specialist agents.
# Rather than giving one monolithic agent every tool and instruction, separating
# concerns reduces prompt dilution and lets the coordinator decide when to
# invoke one or both workers depending on the user's query.
research_team = Team(
    name="Financial Research Team",

    model=Groq(
        id="openai/gpt-oss-120b"
    ),

    members=[
        financial_agent,
        search_agent,
    ],

    # Routing, synthesis, and quality-control rules applied at the team level.
    instructions=[
        "You are a senior financial research team.",
        "Delegate financial analysis to the Financial Agent.",
        "Delegate current news and web research to the Web Search Agent.",
        "Use both agents when the question requires financial data and current news.",
        "Always include the sources used.",
        "Use tables when comparing companies, analysts, or financial metrics.",
        "Clearly separate factual information from analysis.",
        "Generate the final answer in English.",
    ],

    markdown=True,
)


# =============================================================================
# 5. Execution Entrypoint
# =============================================================================
# Running under `__main__` ensures the team definition can be safely imported
# by future evaluation scripts or UI wrappers without triggering an API call.
if __name__ == "__main__":

    # Structured prompt specifying an explicit 6-part deliverable schema.
    # `stream=True` streams tokens progressively to stdout for lower perceived
    # latency during multi-step tool calls and report synthesis.
    research_team.print_response(
        """
        Summarize the recommendations from analysts about
        Netflix (NFLX) investments and share the latest
        information and news.

        Include:
        1. Current stock information
        2. Analyst recommendations
        3. Important financial fundamentals
        4. Recent relevant news
        5. A comparison table
        6. Sources
        """,
        stream=True,
    )
