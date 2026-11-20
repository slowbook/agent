"""Turn an agent run's messages into a clean answer, figures and sources."""

import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from rag.service import resolve_image

IMAGE_MARKER = r"\[\[image:([a-f0-9]{16}_[1-9]\d*)\]\]"
SOURCE_LINE = re.compile(r"^Source: (.+?)(?: \((page|row) (\d+)\))?$", re.MULTILINE)
NOT_COVERED = re.compile(
    r"(don't|do not|doesn't|does not) (cover|contain|mention)"
    r"|no relevant|couldn't find|could not find",
    re.IGNORECASE,
)
RAG_TOOLS = ("query_rag_pipeline", "task")


def extract_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        )
    return ""


def latest_turn(messages: list) -> list:
    """Messages produced after the most recent user message."""
    last_user = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=-1,
    )
    return messages[last_user + 1:]


def final_text(turn: list) -> str:
    for message in reversed(turn):
        if isinstance(message, AIMessage) and not message.tool_calls:
            if text := extract_text(message).strip():
                return text
    return "No final assistant response returned."


def _rag_outputs(turn: list) -> list[str]:
    return [
        extract_text(m)
        for m in turn
        if isinstance(m, ToolMessage) and m.name in RAG_TOOLS
    ]


def build_answer(turn: list) -> dict:
    """Final answer text (markers removed), figures and cited sources.

    The LLM often drops [[image:...]] markers when rewording, so figures are
    recovered from the document-search results of this turn as a fallback.
    """
    text = final_text(turn)
    outputs = _rag_outputs(turn)

    image_ids = re.findall(IMAGE_MARKER, text)
    if not image_ids and not NOT_COVERED.search(text):
        image_ids = [i for out in outputs for i in re.findall(IMAGE_MARKER, out)]

    figures = []
    for image_id in dict.fromkeys(image_ids):
        if record := resolve_image(image_id):
            figures.append({
                "id": image_id,
                "page": record.get("page"),
                "kind": record.get("kind", "image"),
                "caption": record.get("summary", ""),
            })

    sources = []
    if not NOT_COVERED.search(text):
        seen = set()
        for out in outputs:
            for name, label, number in SOURCE_LINE.findall(out):
                key = (name, number)
                if key not in seen:
                    seen.add(key)
                    sources.append({"file": name, "page": int(number) if label == "page" else None})

    # Cite only files the answer actually mentions; if it names none, cite the
    # best match. Search returns 5 chunks and the weaker ones are often unrelated.
    mentioned = [s for s in sources if s["file"].lower() in text.lower()]
    sources = mentioned or sources[:1]

    return {
        "text": re.sub(IMAGE_MARKER, "", text).strip(),
        "figures": figures,
        "sources": sources[:4],
    }
