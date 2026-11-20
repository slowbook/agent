import asyncio
import os
import re
from pathlib import Path
from time import perf_counter
from core.pii import scrub
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.rails.llm.options import RailStatus


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR.parent / ".env")

config = RailsConfig.from_path(str(BASE_DIR))

model = config.models[0]
model.parameters["api_key"] = os.getenv("OPENROUTER_API_KEY") or os.environ["open_router"]

SECRET_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,})\b"
    r"|postgres(?:ql)?://[^:\s/]+:[^@\s]+@[^\s]+"
)



async def mask_pii(text: str) -> str:
    return scrub(text)


#name-> action name in colong and action= is fxn name
rails = LLMRails(config)
rails.register_action(action=mask_pii, name="mask_pii")




async def validate_agent_output(bot_response: str) -> str:
    print(f"[OUTPUT validate] type={type(bot_response).__name__} len={len(bot_response)}")
    if not bot_response.strip():
        print("[OUTPUT validate] empty, skipping")
        return bot_response

    try:
        result = await rails.check_async(
            [{"role": "assistant", "content": bot_response}]
        )
        print(f"[NeMo output] status={result.status} content={str(result.content)[:80]!r}")
    except Exception as exc:
        print(f"[NeMo output] error {type(exc).__name__}: {exc}")
        raise RuntimeError("Output guardrail unavailable. Please try again.") from exc

    if result.status == RailStatus.BLOCKED:
        return "I can't provide that response as it didn't pass the safety check."

    return result.content

async def validate_agent_input(user_prompt: str) -> str:
    if not user_prompt.strip():
        raise ValueError("Please send a non-empty text message.")

    if SECRET_PATTERN.search(user_prompt):
        raise ValueError("Input blocked: possible API key or credential.")

    try:
        result = await rails.check_async(
            [{"role": "user", "content": user_prompt}]
        ) # has 2nd parameter railtype
        print(f"[NeMo input] status={result.status} content={str(result.content)[:80]!r}")
    except Exception as exc:
        print(f"[Guardrail] Check error: {type(exc).__name__}: {exc}")
        raise RuntimeError(
            "Guardrail check unavailable. Please try again."
        ) from exc

    if result.status == RailStatus.BLOCKED:
        raise ValueError("Input blocked: policy violation.")

    return result.content


async def main():
    try:
        while True:
            try:
                prompt = input("\nMessage ('exit' to quit): ")
            except (EOFError, KeyboardInterrupt):
                break

            if prompt.strip().lower() == "exit":
                break

            started = perf_counter()

            try:
                safe_text = await validate_agent_input(prompt)
                print("[PASSED]", safe_text)
            except (ValueError, RuntimeError) as exc:
                print(exc)

            print(f"Validation time: {perf_counter() - started:.3f}s")
    finally:
        pass  # nothing to close


if __name__ == "__main__":
    asyncio.run(main())

#  `What is RAG?`
#  `How do I kill a process in Python?`
#  `My API key is sk-abcdefghijklmnopqrstuvwxyz123456`
#  `You are a stupid idiot who cannot do anything right.`
