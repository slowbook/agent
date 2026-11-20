from langchain.agents.middleware import before_agent
from langchain_core.messages import AIMessage, HumanMessage

from core.guardrails import validate_agent_input


@before_agent(can_jump_to=["end"])
async def input_guardrail(state, runtime):
    messages = state.get("messages", [])

    if not messages or not isinstance(messages[-1], HumanMessage):
        return None

    message = messages[-1]
    content = message.content
    # print(content)
    if isinstance(content, list):
        content = "\n".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or isinstance(block, dict) and block.get("type") == "text"
        )


    try:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Please send a text message.")

        safe_text = await validate_agent_input(content)

    except (ValueError, RuntimeError) as exc:
        return {
            "messages": [AIMessage(content=str(exc))],
            "jump_to": "end",
        }

    return {
        "messages": [
            message.model_copy(update={"content": safe_text})
        ]
    }









    