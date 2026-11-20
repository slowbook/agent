from core.orchestrator import build_deep_agent


async def agent():
    return await build_deep_agent(use_checkpointer=False)