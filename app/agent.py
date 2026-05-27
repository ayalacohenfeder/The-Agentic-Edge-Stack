"""
Part 3 deliverable: Agentic orchestrator (LangChain ReAct).

The agent is given:
    * One tool: ``kubernetes_knowledge_search`` - wraps the Part-2 RAG store.
    * A ReAct-style system prompt telling it WHEN to use the tool.

For every user query the agent decides on its own whether to call the tool
or answer directly. The decision is purely driven by the LLM's reading of
the query against the tool's natural-language description, which is why the
tool description is written carefully below.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Any

from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from app import config
from app.rag import RAGStore

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Singleton RAG store - we don't want to rebuild the index on every call.
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_rag_store() -> RAGStore:
    return RAGStore.from_file(config.DEFAULT_CORPUS)


# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------
# The description below is what the agent reads to decide WHEN to call the tool.
# It must be unambiguous - tell the LLM exactly which kinds of questions it
# covers and which it does NOT.
@tool
def kubernetes_knowledge_search(query: str) -> str:
    """Search the internal Kubernetes documentation knowledge base.

    Use this tool ONLY when the user asks a factual question about Kubernetes
    concepts, components, or APIs - for example: Pods, Deployments, Services,
    Ingress, ConfigMaps, Secrets, Volumes, Namespaces, HPA/VPA, probes, RBAC,
    StatefulSets, DaemonSets.

    DO NOT use this tool for:
      - Greetings ("hi", "hello")
      - General chitchat
      - Math or coding questions unrelated to Kubernetes
      - Questions you can answer from general knowledge with no risk of error

    Input: a short natural-language search query (3-15 words).
    Returns: the top-3 most relevant passages from the docs, each tagged with
    its source and a similarity score.
    """
    store = get_rag_store()
    hits = store.retrieve(query, k=config.TOP_K)
    return store.format_context(hits)


# ---------------------------------------------------------------------------
# ReAct prompt
# ---------------------------------------------------------------------------
# Small models (1B) need:
#   1. A one-shot example of the exact format expected.
#   2. Bias toward using the tool for any Kubernetes-related question.
#   3. Strict rules against putting arguments inline (the most common failure
#      mode for 1B models is `Action: tool(query='x')` instead of two lines).
REACT_PROMPT = PromptTemplate.from_template(
    """You are a helpful Kubernetes assistant.
You have access to ONE tool:

{tools}

# Rules
- For ANY question about Kubernetes (Pods, Deployments, Services, Ingress,
  ConfigMaps, Secrets, Volumes, probes, RBAC, autoscaling, namespaces,
  StatefulSets, DaemonSets, etc.), you MUST call the
  kubernetes_knowledge_search tool BEFORE answering.
- For greetings, math, or off-topic questions, answer directly WITHOUT the tool.
- The valid tool names are: [{tool_names}]

# Output format - follow EXACTLY, one item per line
Question: <the user's question>
Thought: <your reasoning>
Action: <tool name on its own line, no parentheses, no arguments>
Action Input: <plain text query on its own line>
Observation: <will be filled in for you>
Thought: I now know the final answer.
Final Answer: <your answer to the user>

IMPORTANT:
- You may call the tool AT MOST ONCE per question.
- After the Observation is filled in, you MUST immediately produce the
  Final Answer. Do NOT call the tool again.

If no tool is needed, skip to:
Thought: I can answer this directly.
Final Answer: <your answer>

# Example of correct tool use
Question: What does a Service do in Kubernetes?
Thought: This is a Kubernetes concept question, I should search the docs.
Action: kubernetes_knowledge_search
Action Input: Kubernetes Service definition and purpose
Observation: [docs snippets here]
Thought: I now know the final answer.
Final Answer: A Service in Kubernetes provides a stable network endpoint...

# Now your turn

Question: {input}
Thought:{agent_scratchpad}"""
)


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------
def build_agent(verbose: bool = True) -> AgentExecutor:
    # LangChain's create_react_agent automatically injects the "\nObservation:"
    # stop sequence, so we don't pass `stop=` here ourselves.
    llm = ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_HOST,
        temperature=0.0,  # deterministic tool routing
    )
    tools = [kubernetes_knowledge_search]
    agent = create_react_agent(llm, tools, REACT_PROMPT)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=verbose,
        handle_parsing_errors=True,
        # max_iterations=2 means "at most one tool call, then force final answer"
        # which is exactly the right shape for a 1B model + a single tool.
        max_iterations=2,
        early_stopping_method="force",
        return_intermediate_steps=True,
    )


def run_agent(question: str, *, verbose: bool = True) -> dict[str, Any]:
    """Convenience helper that returns the full agent trace."""
    executor = build_agent(verbose=verbose)
    return executor.invoke({"input": question})


# ---------------------------------------------------------------------------
# CLI / demo
# ---------------------------------------------------------------------------
def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run the agent against a query.")
    parser.add_argument("question", nargs="?", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    if args.question is None:
        # Demo: a mix of "needs RAG" and "doesn't need RAG" queries
        demo_queries = [
            "Hello! Who are you?",
            "What is 12 multiplied by 8?",
            "Explain the difference between a Deployment and a StatefulSet in Kubernetes.",
            "How does an Ingress route HTTPS traffic to different services?",
        ]
    else:
        demo_queries = [args.question]

    executor = build_agent(verbose=not args.quiet)

    for q in demo_queries:
        print("\n" + "#" * 78)
        print(f"# USER: {q}")
        print("#" * 78)
        result = executor.invoke({"input": q})
        print("\n>>> FINAL ANSWER:")
        print(result.get("output", "<no output>"))
        steps = result.get("intermediate_steps", [])
        print(f"\n[trace] used tool {len(steps)} time(s).")
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
