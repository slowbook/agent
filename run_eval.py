# """
# Evaluate the live deep agent on the questions in test.py with LangSmith.

# Metrics (all 0..1, higher is better), using the official openevals prompts:
#   1. answer_correctness  - CORRECTNESS_PROMPT: answer vs. the reference answer
#   2. answer_relevance    - ANSWER_RELEVANCE_PROMPT: does it address the question?
#   3. answer_faithfulness - HALLUCINATION_PROMPT: are the answer's claims supported
#                            by the RAG context the agent retrieved in this run?

# Run from the deepagent folder:
#     python eval_agent.py
#     python eval_agent.py --limit 3          # quick smoke test on 3 questions
# """

# import argparse
# import asyncio
# import hashlib
# import importlib.util
# import json
# import os
# from pathlib import Path

# from dotenv import load_dotenv

# BASE = Path(__file__).resolve().parent
# os.chdir(BASE)  # the agent uses relative paths such as ./backend-test
# load_dotenv(BASE / ".env")

# # Create the LangSmith client FIRST, exactly like run_eval.py, before any
# # agent module is imported, so nothing else can change its settings.
# from langsmith import Client, aevaluate
# from langsmith.utils import LangSmithNotFoundError

# client = Client()
# print(f"LangSmith: {client.api_url} | key {str(client.api_key)[:10]}... "
#       f"| workspace {os.getenv('LANGSMITH_WORKSPACE_ID', '-')}")

# from langchain_core.messages import AIMessage
# from langchain_google_genai import ChatGoogleGenerativeAI
# from openevals.llm import create_llm_as_judge
# from openevals.prompts import (
#     ANSWER_RELEVANCE_PROMPT,
#     CORRECTNESS_PROMPT,
#     HALLUCINATION_PROMPT,
# )

# import rag.service as rag_service_module
# from core.orchestrator import build_deep_agent


# # ---------------------------------------------------------------------------
# # 1. Capture every chunk the RAG pipeline returns during a run.
# #    query_rag_pipeline is often called inside rag_specialist (a subagent),
# #    whose tool messages never reach the parent graph's state, so we record
# #    retrievals at the source instead. Works because max_concurrency=1.
# # ---------------------------------------------------------------------------
# _retrieved_contexts: list[dict] = []
# _original_retrieve = rag_service_module.RAGService.retrieve


# def _recording_retrieve(self, question: str) -> str:
#     result = _original_retrieve(self, question)
#     _retrieved_contexts.append({"query": question, "context": result})
#     return result


# rag_service_module.RAGService.retrieve = _recording_retrieve


# # ---------------------------------------------------------------------------
# # 2. Target: run the real agent once per question
# # ---------------------------------------------------------------------------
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
# # 3. LLM judge (Gemini, same key as core/llm.py) + official openevals prompts.
# #    openevals calls .with_structured_output() on it, so keep it a plain
# #    chat model (no .bind()).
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