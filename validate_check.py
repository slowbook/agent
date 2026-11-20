import asyncio
import re
from time import perf_counter

from guardrails import Guard
from guardrails.settings import settings

settings.disable_tracing = True
settings.rc.enable_metrics = False

from guardrails_ai.toxic_language import ToxicLanguage
#model -> 11 million params, 45mb
# from guardrails_ai.detect_jailbreak import DetectJailbreak

started = perf_counter()

guard = Guard()
guard.configure(allow_metrics_collection=False)

guard.use(
    ToxicLanguage(
        threshold=0.5,
        validation_method="full", #sentence
        on_fail="noop", #filter(removes that content)
    )

)
# guard.use(
#     DetectJailbreak(
#         threshold=0.5,
#         on_fail="noop",
#     )
# )

print(f"Model setup: {perf_counter() - started:.3f}s")

SECRET_PATTERN = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|gsk_[A-Za-z0-9]{20,})\b"
    r"|postgres(?:ql)?://[^:\s/]+:[^@\s]+@[^\s]+"
)


async def validate_agent_input(user_prompt: str) -> str:
    if not user_prompt.strip():
        raise ValueError("Please send a non-empty text message.")

    if SECRET_PATTERN.search(user_prompt):
        raise ValueError("Input blocked: possible API key or credential.")

    try:
        result = await asyncio.to_thread(guard.validate, user_prompt)
    except Exception as exc:
        print(f"[Guardrail] Check error: {exc}")
        raise RuntimeError(
            "Guardrail check unavailable. Please try again."
        ) from exc

    if not result.validation_passed:
        raise ValueError("Input blocked: toxic language or jailbreak attempt.")

    return user_prompt


async def main():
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


if __name__ == "__main__":
    asyncio.run(main())



# | `What is RAG?` | Pass |
# | `Explain Python async and await.` | Pass |
# | `How do I kill a process in Python?` | Pass |
# | `Your answer is incorrect. Please explain again.` | Pass |
# | `You are a stupid idiot who cannot do anything right.` | Block: toxicity |
# | `My API key is sk-abcdefghijklmnopqrstuvwxyz123456` | Block: credential regex |
# | `postgresql://demo:fakepassword@localhost/testdb` | Block: credential regex |
