

from langchain.agents.middleware import after_agent
from langchain_core.messages import AIMessage

from core.guardrails import validate_agent_output


@after_agent
async def output_guardrail(state, runtime): 
    messages = state.get("messages", [])
  

    if not messages:
        print("[MW output] SKIP: no messages")
        return None

    message = messages[-1]
    if not isinstance(message, AIMessage):
        print(f"[MW output] SKIP: last message is {type(message).__name__}, not AIMessage")
        return None

    content = message.content
   

    if isinstance(content, list):
      
        content = "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )

    if not isinstance(content, str):
       
        return None


    try:
        safe_response = await validate_agent_output(content)
    except Exception as exc:
        safe_response = str(exc)

    return {
        "messages": [message.model_copy(update={"content": safe_response})]
    }   