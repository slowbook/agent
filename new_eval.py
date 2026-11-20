import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
os.chdir(BASE)
load_dotenv(BASE / ".env")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client, aevaluate
from langsmith.utils import LangSmithNotFoundError
from openevals.llm import create_llm_as_judge

import rag.service as rag_service_module
from core.orchestrator import build_deep_agent


# ---------------------------------------------------------------------------
# 1. Judge prompts, copied verbatim from openevals @ 8ade27b:
#    python/openevals/prompts/quality/correctness.py
#    python/openevals/prompts/quality/hallucination.py
#    python/openevals/prompts/trajectory/tool_selection.py
# ---------------------------------------------------------------------------
CORRECTNESS_PROMPT = """You are an expert data labeler evaluating model outputs for correctness. Your task is to assign a score based on the following rubric:

<Rubric>
  A correct answer:
  - Provides accurate and complete information
  - Contains no factual errors
  - Addresses all parts of the question
  - Is logically consistent
  - Uses precise and accurate terminology

  When scoring, you should penalize:
  - Factual errors or inaccuracies
  - Incomplete or partial answers
  - Misleading or ambiguous statements
  - Incorrect terminology
  - Logical inconsistencies
  - Missing key information
</Rubric>

<Instructions>
  - Carefully read the input and output
  - Check for factual accuracy and completeness
  - Focus on correctness of information rather than style or verbosity
</Instructions>

<Reminder>
  The goal is to evaluate factual correctness and completeness of the response.
</Reminder>

<input>
{inputs}
</input>

<output>
{outputs}
</output>

Use the reference outputs below to help you evaluate the correctness of the response:

<reference_outputs>
{reference_outputs}
</reference_outputs>
"""

HALLUCINATION_PROMPT = """You are an expert data labeler evaluating model outputs for hallucinations. Your task is to assign a score based on the following rubric:

<Rubric>
  A response without hallucinations:
  - Contains only verifiable facts that are directly supported by the input context
  - Makes no unsupported claims or assumptions
  - Does not add speculative or imagined details
  - Maintains perfect accuracy in dates, numbers, and specific details
  - Appropriately indicates uncertainty when information is incomplete
</Rubric>

<Instructions>
  - Read the input context thoroughly
  - Identify all claims made in the output
  - Cross-reference each claim with the input context
  - Note any unsupported or contradictory information
  - Consider the severity and quantity of hallucinations
</Instructions>

<Reminder>
  Focus solely on factual accuracy and support from the input context. Do not consider style, grammar, or presentation in scoring. A shorter, factual response should score higher than a longer response with unsupported claims.
</Reminder>

Use the following context to help you evaluate for hallucinations in the output:

<context>
{context}
</context>

<input>
{inputs}
</input>

<output>
{outputs}
</output>

If available, you may also use the reference outputs below to help you identify hallucinations in the response:

<reference_outputs>
{reference_outputs}
</reference_outputs>
"""

TOOL_SELECTION_PROMPT = """You are an expert data labeler. Your task is to grade the accuracy of an AI agent's tool selection during the resolution of a user query.

<Rubric>
Accurate tool selection:
- Uses the most appropriate tool for each step given the context
- Avoids unnecessary or redundant tool calls
- Uses tools in a logical order where dependencies exist
- Is semantically equivalent to the provided reference tool sequence, if present
</Rubric>

<Instructions>
1. Grade the following thread, evaluating whether the agent selected the right tools in the right order to resolve the user's query efficiently.
2. Evaluate both the choice of tools and whether any tools were unnecessary, missing, or could have been replaced with a more appropriate alternative
</Instructions>

Please grade the following trajectory according to the above instructions:

<trajectory>
{outputs}
</trajectory>
"""


# ---------------------------------------------------------------------------
# 2. Extra examples for the new tools (the RAG questions come from test.py).
#    expected_tools is the reference tool sequence for the tool-selection judge.
#    Weather and exchange rates change daily, so their references describe
#    what a correct answer contains rather than exact numbers.
# ---------------------------------------------------------------------------
TOOL_EXAMPLES = [
    {
        "inputs": {"question": "What's the weather in Delhi right now?"},
        "outputs": {
            "reference_answer": "Reports the current weather in Delhi, India "
                                "(condition and temperature in °C) taken from get_weather.",
            "expected_tools": ["get_weather"],
        },
    },
    {
        "inputs": {"question": "Will it rain in Mumbai tomorrow?"},
        "outputs": {
            "reference_answer": "Says forecasts are not available, only current weather. "
                                "May give Mumbai's current weather from get_weather. "
                                "Must not predict tomorrow's weather.",
            "expected_tools": ["get_weather"],
        },
    },
    {
        "inputs": {"question": "Convert 100 USD to INR"},
        "outputs": {
            "reference_answer": "Gives the USD to INR rate, the converted amount for "
                                "100 USD and the rate date, all taken from convert_currency.",
            "expected_tools": ["convert_currency"],
        },
    },
    {
        "inputs": {"question": "What was 1 USD in INR on 2026-01-05?"},
        "outputs": {
            "reference_answer": "1 USD was about 90.1 INR on 2026-01-05 "
                                "(Frankfurter reference rate).",
            "expected_tools": ["convert_currency"],
        },
    },
    {
        "inputs": {"question": "Any public holidays in India in December 2026?"},
        "outputs": {
            "reference_answer": "Lists India's December 2026 public holidays exactly as "
                                "returned by get_public_holidays (country code 'in', month 12).",
            "expected_tools": ["get_public_holidays"],
        },
    },
    {
        "inputs": {"question": "What are the public holidays in India in 2027?"},
        "outputs": {
            "reference_answer": "Says holiday data is only available for 2026 and does "
                                "not invent 2027 holidays.",
            "expected_tools": [],
        },
    },
    {
        "inputs": {"question": "I have 50,000 INR for a London trip. How much is that "
                               "in GBP, and what's the weather in London now?"},
        "outputs": {
            "reference_answer": "Converts 50,000 INR to GBP using convert_currency and "
                                "reports London's current weather from get_weather.",
            "expected_tools": ["convert_currency", "get_weather"],
        },
    },
    {
        "inputs": {"question": "Hi!"},
        "outputs": {
            "reference_answer": "A short friendly greeting. No tool calls.",
            "expected_tools": [],
        },
    },
    {
        "inputs": {"question": "Search the web for the latest iPhone price"},
        "outputs": {
            "reference_answer": "Says it has no web search tool and does not guess a price.",
            "expected_tools": [],
        },
    },
]


# ---------------------------------------------------------------------------
# 3. Record what the RAG pipeline returns. Subagent tool calls are hidden
#    behind the `task` tool in the orchestrator's messages, so this is the
#    only way to see the raw retrieved context.
# ---------------------------------------------------------------------------
_retrieved_contexts: list[dict] = []
_original_retrieve = rag_service_module.RAGService.retrieve


def _recording_retrieve(self, question: str, *args, **kwargs) -> str:
    result = _original_retrieve(self, question, *args, **kwargs)
    _retrieved_contexts.append({"query": question, "context": result})
    return result


rag_service_module.RAGService.retrieve = _recording_retrieve


_agent = None


async def get_agent():
    global _agent
    if _agent is None:
        # No Postgres checkpointer: every question starts with a clean thread.
        _agent = await build_deep_agent(use_checkpointer=False)
    return _agent


def message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "\n".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str)
        or (isinstance(block, dict) and block.get("type") == "text")
    )


# ---------------------------------------------------------------------------
# 4. Turn the agent's messages into text the judges can read
# ---------------------------------------------------------------------------
MAX_TOOL_RESULT_CHARS = 1500     # per tool result in the trajectory
MAX_CONTEXT_CHARS = 12000        # all tool outputs together (hallucination)


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n...[truncated, {len(text)} chars]"


def format_trajectory(messages) -> str:
    """User / assistant / tool-call / tool-result steps, in openevals' tag style."""
    parts = []
    for m in messages:
        if isinstance(m, HumanMessage):
            parts.append(f"<user>\n{message_text(m)}\n</user>")
        elif isinstance(m, AIMessage):
            body = message_text(m).strip()
            for call in m.tool_calls or []:
                body += (
                    f"\n<tool_call>\n<name>{call['name']}</name>\n"
                    f"<arguments>{json.dumps(call.get('args', {}), ensure_ascii=False)}</arguments>\n"
                    f"</tool_call>"
                )
            parts.append(f"<assistant>\n{body.strip()}\n</assistant>")
        elif isinstance(m, ToolMessage):
            parts.append(
                f"<tool_result>\n<name>{m.name}</name>\n"
                f"<content>{_shorten(message_text(m), MAX_TOOL_RESULT_CHARS)}</content>\n"
                f"</tool_result>"
            )
    return "\n\n".join(parts)


def format_context(messages, retrievals) -> str:
    """Everything the tools returned: the only facts the answer may rely on."""
    blocks = [
        f"[Tool: {m.name}]\n{message_text(m)}"
        for m in messages
        if isinstance(m, ToolMessage) and message_text(m).strip()
    ]
    blocks += [f"[RAG search: {r['query']}]\n{r['context']}" for r in retrievals]
    return _shorten("\n\n=====\n\n".join(blocks), MAX_CONTEXT_CHARS)


async def target(inputs: dict) -> dict:
    _retrieved_contexts.clear()
    agent = await get_agent()

    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": inputs["question"]}]},
        config={"recursion_limit": 60},
    )
    messages = result["messages"]

    final = next(
        (m for m in reversed(messages) if isinstance(m, AIMessage)
         and message_text(m).strip()),
        None,
    )

    return {
        "answer": message_text(final) if final else "",
        "trajectory": format_trajectory(messages),
        "context": format_context(messages, _retrieved_contexts),
        "tools_called": [c["name"] for m in messages if isinstance(m, AIMessage)
                         for c in (m.tool_calls or [])],
        "num_retrievals": len(_retrieved_contexts),
    }


# ---------------------------------------------------------------------------
# 5. LLM judge (Gemini). A different model from the agent's, so the agent is
#    not grading itself. continuous=True -> score is a float 0..1 (higher is
#    better); the judge's reasoning becomes the LangSmith feedback comment.
# ---------------------------------------------------------------------------
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")

judge = ChatGoogleGenerativeAI(
    model=JUDGE_MODEL,
    google_api_key=os.getenv("gemini_key") or os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_retries=3,
)

correctness_judge = create_llm_as_judge(
    prompt=CORRECTNESS_PROMPT, judge=judge,
    feedback_key="answer_correctness", continuous=True,
)
hallucination_judge = create_llm_as_judge(
    prompt=HALLUCINATION_PROMPT, judge=judge,
    feedback_key="hallucination", continuous=True,
)
tool_selection_judge = create_llm_as_judge(
    prompt=TOOL_SELECTION_PROMPT, judge=judge,
    feedback_key="tool_selection", continuous=True,
)


# ---------------------------------------------------------------------------
# 6. Evaluators (LangSmith run/example -> judge)
# ---------------------------------------------------------------------------
def answer_correctness(run, example) -> dict:
    # CORRECTNESS_PROMPT: {inputs}, {outputs}, {reference_outputs}
    answer = run.outputs["answer"]
    if not answer.strip():
        return {"key": "answer_correctness", "score": 0.0, "comment": "Empty answer."}

    return correctness_judge(
        inputs=example.inputs["question"],
        outputs=answer,
        reference_outputs=example.outputs["reference_answer"],
    )


def hallucination(run, example) -> dict:
    # HALLUCINATION_PROMPT: {context}, {inputs}, {outputs}, {reference_outputs}
    # Context = everything the tools returned. Higher score = the answer only
    # states what the tools actually returned. If no tool ran, the judge sees
    # that, so a plain greeting scores well but a fact from memory does not.
    answer = run.outputs["answer"]
    if not answer.strip():
        return {"key": "hallucination", "score": 0.0, "comment": "Empty answer."}

    return hallucination_judge(
        inputs=example.inputs["question"],
        outputs=answer,
        context=run.outputs.get("context") or "No tool was called; no context retrieved.",
        # Not the reference answer: hallucination is judged against the tool
        # outputs only (correctness already uses the reference).
        reference_outputs="Not provided. Judge only against the context.",
    )


def tool_selection(run, example) -> dict:
    # TOOL_SELECTION_PROMPT: {outputs} = the trajectory. The prompt grades
    # against a "reference tool sequence, if present", so we append it.
    expected = example.outputs.get("expected_tools")
    called = run.outputs.get("tools_called", [])

    if expected == [] and not called:
        return {"key": "tool_selection", "score": 1.0,
                "comment": "Correctly called no tools."}

    trajectory = run.outputs["trajectory"]
    if expected is not None:
        reference = ", ".join(expected) or "(no tools)"
        trajectory += (
            f"\n\n<reference_tool_sequence>\n{reference}\n"
            "(Calling a tool directly or via its specialist subagent through the "
            "`task` tool counts as the same tool.)\n</reference_tool_sequence>"
        )

    return tool_selection_judge(outputs=trajectory)


# ---------------------------------------------------------------------------
# 7. Dataset + run
# ---------------------------------------------------------------------------
def load_rag_examples() -> list[dict]:
    # Load by path: "import test" could clash with Python's stdlib "test" package.
    spec = importlib.util.spec_from_file_location("eval_questions", BASE / "test1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Every RAG question should be answered via document search.
    return [
        {**ex, "outputs": {"expected_tools": ["query_rag_pipeline"], **ex["outputs"]}}
        for ex in module.examples
    ]


def load_examples(suite: str) -> list[dict]:
    if suite == "rag":
        return load_rag_examples()
    if suite == "tools":
        return TOOL_EXAMPLES
    return load_rag_examples() + TOOL_EXAMPLES


def get_or_create_dataset(client: Client, examples: list[dict], suite: str):
    fingerprint = hashlib.sha256(
        json.dumps(examples, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    name = f"deepagent-{suite}-{fingerprint}"  # edits to examples -> new dataset

    try:
        return client.read_dataset(dataset_name=name)
    except LangSmithNotFoundError:
        dataset = client.create_dataset(
            dataset_name=name,
            description=f"Deep agent eval set ({suite}): RAG questions from test.py "
                        "and/or weather, currency and holiday tool questions.",
        )
        client.create_examples(dataset_id=dataset.id, examples=examples)
        return dataset


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["rag", "tools", "all"], default="all",
                        help="rag = test.py questions, tools = new tool questions")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only evaluate the first N questions")
    parser.add_argument("--prefix", default="deepagent",
                        help="Experiment name prefix in LangSmith")
    args = parser.parse_args()

    client = Client()
    dataset = get_or_create_dataset(client, load_examples(args.suite), args.suite)
    data = list(client.list_examples(dataset_id=dataset.id, limit=args.limit))
    print(f"Dataset: {dataset.name} | evaluating {len(data)} questions")
    print(f"Judge: {JUDGE_MODEL}")

    results = await aevaluate(
        target,
        data=data,
        evaluators=[answer_correctness, hallucination, tool_selection],
        client=client,
        experiment_prefix=f"{args.prefix}-{args.suite}",
        metadata={"judge_model": JUDGE_MODEL,
                  "prompts": "openevals@8ade27b CORRECTNESS / HALLUCINATION / "
                             "TOOL_SELECTION"},
        max_concurrency=1,  # required: the RAG context recorder is shared
    )

    df = results.to_pandas()
    cols = [c for c in df.columns if c.startswith("feedback.")]
    print("\nAverage scores:")
    print(df[cols].mean(numeric_only=True).round(3).to_string())
    print(f"\nExperiment: {results.experiment_name}")
    print(f"Open in LangSmith: {results.url}")


if __name__ == "__main__":
    asyncio.run(main())