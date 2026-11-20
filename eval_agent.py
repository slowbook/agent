

# import argparse
# import asyncio
# import hashlib
# import importlib.util
# import json
# import os
# from pathlib import Path

# from dotenv import load_dotenv

# BASE = Path(__file__).resolve().parent
# os.chdir(BASE) 
# load_dotenv(BASE / ".env")

# from langchain_core.messages import AIMessage
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langsmith import Client, aevaluate
# from langsmith.utils import LangSmithNotFoundError
# from openevals.llm import create_llm_as_judge
# from openevals.prompts import (
#     ANSWER_RELEVANCE_PROMPT,
#     CORRECTNESS_PROMPT,
#     HALLUCINATION_PROMPT,
# )

# import rag.service as rag_service_module
# from core.orchestrator import build_deep_agent



# _retrieved_contexts: list[dict] = []
# _original_retrieve = rag_service_module.RAGService.retrieve


# def _recording_retrieve(self, question: str) -> str:
#     result = _original_retrieve(self, question)
#     _retrieved_contexts.append({"query": question, "context": result})
#     return result


# rag_service_module.RAGService.retrieve = _recording_retrieve


# _agent = None


# async def get_agent():
#     global _agent
#     if _agent is None:
#         # No Postgres checkpointer: every question starts with a clean thread.
#         _agent = await build_deep_agent(use_checkpointer=False)
#     return _agent


# def message_text(message) -> str:
#     content = message.content
#     if isinstance(content, str):
#         return content
#     return "\n".join(
#         block if isinstance(block, str) else block.get("text", "")
#         for block in content
#         if isinstance(block, str)
#         or (isinstance(block, dict) and block.get("type") == "text")
#     )


# async def target(inputs: dict) -> dict:
#     _retrieved_contexts.clear()
#     agent = await get_agent()

#     result = await agent.ainvoke(
#         {"messages": [{"role": "user", "content": inputs["question"]}]},
#         config={"recursion_limit": 60},
#     )

#     final = next(
#         (m for m in reversed(result["messages"]) if isinstance(m, AIMessage)
#          and message_text(m).strip()),
#         None,
#     )

#     retrievals = list(_retrieved_contexts)
#     return {
#         "answer": message_text(final) if final else "",
#         "context": "\n\n=====\n\n".join(
#             f"[Search query: {r['query']}]\n{r['context']}" for r in retrievals
#         ),
#         "num_retrievals": len(retrievals),
#     }


# # ---------------------------------------------------------------------------
# # 3. LLM judge (OpenRouter) + official openevals prompts.
# #    Use a different/stronger model than the agent's gpt-4o-mini so the
# #    agent is not grading itself. Keep it a plain ChatOpenAI (no .bind()):
# #    openevals calls .with_structured_output() on it.
# # ---------------------------------------------------------------------------
# JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")

# judge = ChatGoogleGenerativeAI(
#     model=JUDGE_MODEL,
#     google_api_key=os.getenv("gemini_key") or os.getenv("GEMINI_API_KEY"),
#     temperature=0,
#     max_retries=3,
# )

# # continuous=True -> score is a float 0..1 (higher is better);
# # the judge's reasoning is stored as the LangSmith feedback comment.
# correctness_judge = create_llm_as_judge(
#     prompt=CORRECTNESS_PROMPT,
#     judge=judge,
#     feedback_key="answer_correctness",
#     continuous=True,
# )

# relevance_judge = create_llm_as_judge(
#     prompt=ANSWER_RELEVANCE_PROMPT,
#     judge=judge,
#     feedback_key="answer_relevance",
#     continuous=True,
# )

# faithfulness_judge = create_llm_as_judge(
#     prompt=HALLUCINATION_PROMPT,
#     judge=judge,
#     feedback_key="answer_faithfulness",
#     continuous=True,
# )


# # ---------------------------------------------------------------------------
# # 4. Evaluators (LangSmith run/example -> openevals judge)
# # ---------------------------------------------------------------------------
# def answer_correctness(run, example) -> dict:
#     # CORRECTNESS_PROMPT uses {inputs}, {outputs}, {reference_outputs}
#     return correctness_judge(
#         inputs=example.inputs["question"],
#         outputs=run.outputs["answer"],
#         reference_outputs=example.outputs["reference_answer"],
#     )


# def answer_relevance(run, example) -> dict:
#     # ANSWER_RELEVANCE_PROMPT uses {inputs}, {outputs}
#     answer = run.outputs["answer"]
#     if not answer.strip():
#         return {"key": "answer_relevance", "score": 0.0, "comment": "Empty answer."}

#     return relevance_judge(
#         inputs=example.inputs["question"],
#         outputs=answer,
#     )


# def answer_faithfulness(run, example) -> dict:
#     # HALLUCINATION_PROMPT uses {context}, {inputs}, {outputs}, {reference_outputs}.
#     # Higher score = fewer hallucinations = more faithful to the retrieved context.
#     answer = run.outputs["answer"]
#     context = run.outputs.get("context", "")

#     if not answer.strip():
#         return {"key": "answer_faithfulness", "score": 0.0, "comment": "Empty answer."}
#     if not context.strip():
#         return {
#             "key": "answer_faithfulness",
#             "score": 0.0,
#             "comment": "Agent never called the RAG pipeline; answer is ungrounded.",
#         }

#     return faithfulness_judge(
#         inputs=example.inputs["question"],
#         outputs=answer,
#         context=context,
#         # The prompt needs this placeholder filled. We deliberately do NOT pass
#         # the reference answer, so faithfulness is judged against the
#         # retrieved context only (correctness already uses the reference).
#         reference_outputs="Not provided. Judge only against the context.",
#     )


# # ---------------------------------------------------------------------------
# # 5. Dataset from test.py + run
# # ---------------------------------------------------------------------------
# def load_examples() -> list[dict]:
#     # Load by path: "import test" could clash with Python's stdlib "test" package.
#     spec = importlib.util.spec_from_file_location("eval_questions", BASE / "test.py")
#     module = importlib.util.module_from_spec(spec)
#     spec.loader.exec_module(module)
#     return module.examples


# def get_or_create_dataset(client: Client, examples: list[dict]):
#     fingerprint = hashlib.sha256(
#         json.dumps(examples, sort_keys=True).encode("utf-8")
#     ).hexdigest()[:10]
#     name = f"deepagent-transformer-qa-{fingerprint}"  # edits to test.py -> new dataset

#     try:
#         return client.read_dataset(dataset_name=name)
#     except LangSmithNotFoundError:
#         dataset = client.create_dataset(
#             dataset_name=name,
#             description="Questions about 'Attention Is All You Need' from test.py",
#         )
#         client.create_examples(dataset_id=dataset.id, examples=examples)
#         return dataset


# async def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--limit", type=int, default=None,
#                         help="Only evaluate the first N questions")
#     parser.add_argument("--prefix", default="deepagent-rag",
#                         help="Experiment name prefix in LangSmith")
#     args = parser.parse_args()

#     client = Client()
#     dataset = get_or_create_dataset(client, load_examples())
#     data = list(client.list_examples(dataset_id=dataset.id, limit=args.limit))
#     print(f"Dataset: {dataset.name} | evaluating {len(data)} questions")

#     results = await aevaluate(
#         target,
#         data=data,
#         evaluators=[answer_correctness, answer_relevance, answer_faithfulness],
#         client=client,
#         experiment_prefix=args.prefix,
#         metadata={"agent_model": "openrouter/openai/gpt-4o-mini",
#                   "judge_model": JUDGE_MODEL,
#                   "prompts": "openevals CORRECTNESS / ANSWER_RELEVANCE / HALLUCINATION"},
#         max_concurrency=1,  # required: the context recorder is shared
#     )

#     df = results.to_pandas()
#     cols = [c for c in df.columns if c.startswith("feedback.")]
#     print("\nAverage scores:")
#     print(df[cols].mean(numeric_only=True).round(3).to_string())
#     print(f"\nExperiment: {results.experiment_name}")
#     print(f"Open in LangSmith: {results.url}")


# if __name__ == "__main__":
#     asyncio.run(main())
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
from openevals.prompts import (
    ANSWER_RELEVANCE_PROMPT,
    CORRECTNESS_PROMPT,
    HALLUCINATION_PROMPT,
    TOOL_SELECTION_PROMPT,
)

import rag.service as rag_service_module
from core.orchestrator import build_deep_agent


# ---------------------------------------------------------------------------
# 1. Record what the RAG pipeline returns (kept for the num_retrievals metric)
# ---------------------------------------------------------------------------
_retrieved_contexts: list[dict] = []
_original_retrieve = rag_service_module.RAGService.retrieve


def _recording_retrieve(self, question: str) -> str:
    result = _original_retrieve(self, question)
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
# 2. Turn the agent's messages into text the judges can read
# ---------------------------------------------------------------------------
MAX_TOOL_RESULT_CHARS = 1500     # per tool result in the trajectory (tool selection)
MAX_TOOL_CONTEXT_CHARS = 12000   # all tool results together (tool hallucination)


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n...[truncated, {len(text)} chars]"


def format_trajectory(messages) -> str:
    """User / assistant / tool-call / tool-result steps, in the same tag style
    openevals uses for trajectories."""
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


def format_tool_outputs(messages) -> str:
    """Everything the tools returned: the only facts the final answer may rely on."""
    blocks = [
        f"[Tool: {m.name}]\n{message_text(m)}"
        for m in messages
        if isinstance(m, ToolMessage) and message_text(m).strip()
    ]
    return _shorten("\n\n=====\n\n".join(blocks), MAX_TOOL_CONTEXT_CHARS)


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
        "tool_outputs": format_tool_outputs(messages),
        "tools_called": [c["name"] for m in messages if isinstance(m, AIMessage)
                         for c in (m.tool_calls or [])],
        "num_retrievals": len(_retrieved_contexts),
    }


# ---------------------------------------------------------------------------
# 3. LLM judge (Gemini) + official openevals prompts.
#    A different model from the agent's gpt-4o-mini, so the agent is not
#    grading itself. openevals calls .with_structured_output() on it.
# ---------------------------------------------------------------------------
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.1-flash-lite")

judge = ChatGoogleGenerativeAI(
    model=JUDGE_MODEL,
    google_api_key=os.getenv("gemini_key") or os.getenv("GEMINI_API_KEY"),
    temperature=0,
    max_retries=3,
)

# continuous=True -> score is a float 0..1 (higher is better);
# the judge's reasoning is stored as the LangSmith feedback comment.
correctness_judge = create_llm_as_judge(
    prompt=CORRECTNESS_PROMPT,
    judge=judge,
    feedback_key="answer_correctness",
    continuous=True,
)

relevance_judge = create_llm_as_judge(
    prompt=ANSWER_RELEVANCE_PROMPT,
    judge=judge,
    feedback_key="answer_relevance",
    continuous=True,
)

tool_hallucination_judge = create_llm_as_judge(
    prompt=HALLUCINATION_PROMPT,
    judge=judge,
    feedback_key="tool_hallucination",
    continuous=True,
)

tool_selection_judge = create_llm_as_judge(
    prompt=TOOL_SELECTION_PROMPT,
    judge=judge,
    feedback_key="tool_selection",
    continuous=True,
)


# ---------------------------------------------------------------------------
# 4. Evaluators (LangSmith run/example -> openevals judge)
# ---------------------------------------------------------------------------
def answer_correctness(run, example) -> dict:
    # CORRECTNESS_PROMPT uses {inputs}, {outputs}, {reference_outputs}
    answer = run.outputs["answer"]
    if not answer.strip():
        return {"key": "answer_correctness", "score": 0.0, "comment": "Empty answer."}

    return correctness_judge(
        inputs=example.inputs["question"],
        outputs=answer,
        reference_outputs=example.outputs["reference_answer"],
    )


def answer_relevance(run, example) -> dict:
    # ANSWER_RELEVANCE_PROMPT uses {inputs}, {outputs}
    answer = run.outputs["answer"]
    if not answer.strip():
        return {"key": "answer_relevance", "score": 0.0, "comment": "Empty answer."}

    return relevance_judge(
        inputs=example.inputs["question"],
        outputs=answer,
    )


def tool_hallucination(run, example) -> dict:
    # HALLUCINATION_PROMPT uses {context}, {inputs}, {outputs}, {reference_outputs}.
    # Context = everything the agent's tools returned (RAG search and any other
    # tool). Higher score = the answer only states what the tools actually returned.
    answer = run.outputs["answer"]
    tool_outputs = run.outputs.get("tool_outputs", "")

    if not answer.strip():
        return {"key": "tool_hallucination", "score": 0.0, "comment": "Empty answer."}
    if not tool_outputs.strip():
        return {
            "key": "tool_hallucination",
            "score": 0.0,
            "comment": "Agent called no tools; the answer is not grounded in any tool output.",
        }

    return tool_hallucination_judge(
        inputs=example.inputs["question"],
        outputs=answer,
        context=tool_outputs,
        # The prompt needs this placeholder filled. We deliberately do NOT pass
        # the reference answer, so hallucination is judged against the tool
        # outputs only (correctness already uses the reference).
        reference_outputs="Not provided. Judge only against the context.",
    )


def tool_selection(run, example) -> dict:
    # TOOL_SELECTION_PROMPT uses {outputs} = the full trajectory
    # (user question, tool calls with arguments, tool results, final answer).
    if not run.outputs.get("tools_called"):
        return {"key": "tool_selection", "score": 0.0,
                "comment": "Agent called no tools."}

    return tool_selection_judge(outputs=run.outputs["trajectory"])


# ---------------------------------------------------------------------------
# 5. Dataset from test.py + run
# ---------------------------------------------------------------------------
def load_examples() -> list[dict]:
    # Load by path: "import test" could clash with Python's stdlib "test" package.
    spec = importlib.util.spec_from_file_location("eval_questions", BASE / "test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.examples


def get_or_create_dataset(client: Client, examples: list[dict]):
    fingerprint = hashlib.sha256(
        json.dumps(examples, sort_keys=True).encode("utf-8")
    ).hexdigest()[:10]
    name = f"deepagent-transformer-qa-{fingerprint}"  # edits to test.py -> new dataset

    try:
        return client.read_dataset(dataset_name=name)
    except LangSmithNotFoundError:
        dataset = client.create_dataset(
            dataset_name=name,
            description="Questions about 'Attention Is All You Need' from test.py",
        )
        client.create_examples(dataset_id=dataset.id, examples=examples)
        return dataset


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None,
                        help="Only evaluate the first N questions")
    parser.add_argument("--prefix", default="deepagent-rag",
                        help="Experiment name prefix in LangSmith")
    args = parser.parse_args()

    client = Client()
    dataset = get_or_create_dataset(client, load_examples())
    data = list(client.list_examples(dataset_id=dataset.id, limit=args.limit))
    print(f"Dataset: {dataset.name} | evaluating {len(data)} questions")
    print(f"Judge: {JUDGE_MODEL}")

    results = await aevaluate(
        target,
        data=data,
        evaluators=[answer_correctness, answer_relevance,
                    tool_hallucination, tool_selection],
        client=client,
        experiment_prefix=args.prefix,
        metadata={"agent_model": "openrouter/openai/gpt-4o-mini",
                  "judge_model": JUDGE_MODEL,
                  "prompts": "openevals CORRECTNESS / ANSWER_RELEVANCE / "
                             "HALLUCINATION (tool outputs) / TOOL_SELECTION"},
        max_concurrency=1,  # required: the context recorder is shared
    )

    df = results.to_pandas()
    cols = [c for c in df.columns if c.startswith("feedback.")]
    print("\nAverage scores:")
    print(df[cols].mean(numeric_only=True).round(3).to_string())
    print(f"\nExperiment: {results.experiment_name}")
    print(f"Open in LangSmith: {results.url}")


if __name__ == "__main__":
    asyncio.run(main())