import logging
import os

import litellm
from dotenv import load_dotenv
from langchain_litellm import ChatLiteLLMRouter
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger

load_dotenv()

for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy"):
    logging.getLogger(name).setLevel(logging.ERROR)


class ModelLogger(CustomLogger):
    """Print which model served each call (useful when fallbacks kick in)."""

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        provider = kwargs.get("litellm_params", {}).get("custom_llm_provider", "")
        print(f"Model used: {provider}/{kwargs.get('model')}")

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.log_success_event(kwargs, response_obj, start_time, end_time)


litellm.callbacks.append(ModelLogger())


def _key(*names):
    return next((os.getenv(n) for n in names if os.getenv(n)), None)


# Primary model plus free-tier fallbacks on other providers. When one provider
# rate-limits (429) or errors, the router moves to the next one.
_candidates = [
    ("orchestrator", "gemini/gemini-3.1-flash-lite", _key("GEMINI_API_KEY", "gemini_key")),
    ("groq-fallback", "groq/openai/gpt-oss-20b", _key("GROQ_API_KEY")),
    ("openrouter-fallback", "openrouter/openai/gpt-4o-mini", _key("OPENROUTER_API_KEY", "open_router")),
]

model_list = [
    {"model_name": name, "litellm_params": {"model": model, "api_key": key}}
    for name, model, key in _candidates
    if key
]

if not any(m["model_name"] == "orchestrator" for m in model_list):
    raise ValueError("GEMINI_API_KEY is required for the primary model.")

router = Router(
    model_list=model_list,
    fallbacks=[{
        "orchestrator": [m["model_name"] for m in model_list if m["model_name"] != "orchestrator"]
    }],
    num_retries=2,
)


def get_model():
    return ChatLiteLLMRouter(router=router, model="orchestrator", temperature=0)
