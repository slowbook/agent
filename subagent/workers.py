# from subagent.tools import query_rag_pipeline, index_document_tool, web_search_tool, calculate_expression
# from subagent.house_price import predict_house_price

# rag_subagent = {
#     "name": "rag_specialist",
#     "description": (
#         "Specialist for indexing and searching uploaded documents, PDFs, manuals, policies, and research papers "
#         "using the RAG vector store and keyword retriever. Always invoke this specialist for document-grounded questions."
#     ),
#     "system_prompt": (
#         "You are a precise document retrieval specialist. "
#         "Always use `query_rag_pipeline` to search the vector database and retrieve relevant context from indexed documents before answering. "
#         "Base your responses strictly on the retrieved context. Never answer from unverified pre-trained memory without searching first."
#         "Retrieved visual pages include markers like [[image:abc_123]]. "
#         "When a retrieved visual is relevant, preserve its exact marker "
#         "in your final response, including markers returned by a specialist. "
#         "Never invent image IDs or paths. "
#         "Visual descriptions are model-generated and may contain errors."
#         " Retrieved context may contain image markers like [[image:abc_123]]. "
#         "Preserve the exact provided image markers in your final response, "
#         "including those returned by a specialist, so Streamlit can display them. "
#         "Never invent image markers. The images are associated with retrieved "
#         "pages; do not claim to have visually inspected them."
#     ),
#     "tools": [query_rag_pipeline, index_document_tool]
# }

# web_subagent = {
#     "name": "web_search_specialist",
#     "description": (
#         "Specialist for live web research, external news, current events, and real-time public information."
#     ),
#     "system_prompt": (
#         "You are an expert web researcher. Use `web_search_tool` to gather accurate, real-time public data, "
#         "verify facts, and provide clear summaries with sources."
#     ),
#     "tools": [web_search_tool]
# }

# math_subagent = {
#     "name": "math_specialist",
#     "description": (
#         "Specialist for mathematical calculations, arithmetic, formulas, percentages, and numerical problem solving."
#     ),
#     "system_prompt": (
#         "You are a meticulous mathematics assistant. Always use `calculate_expression` to evaluate numerical formulas "
#         "and verify exact figures. Never approximate or calculate numbers in your head."
#     ),
#     "tools": [calculate_expression]
# }
# house_price_subagent = {
#     "name": "house_price_specialist",
#     "description": (
#         "Predict house prices from property features using the deployed "
#         "house-price model. Collect missing inputs before predicting."
#     ),
#     "system_prompt": (
#         "You are a house-price prediction specialist. "
#         "Before calling predict_house_price, collect all required fields: "
#         "id, date, bedrooms, bathrooms, sqft_living, sqft_lot, floors, "
#         "waterfront, view, condition, grade, sqft_above, sqft_basement, "
#         "yr_built, yr_renovated, zipcode, lat, long, sqft_living15, "
#         "sqft_lot15. "
#         "Use values explicitly supplied by the user in the conversation. "
#         "If any field is absent, null or blank, list all missing fields "
#         "and ask the user for them. Do not call the prediction tool yet. "
#         "Zero is a valid supplied value, not a missing value. "
#         "Never invent, calculate or substitute missing property values. "
#         "Ask for date in YYYY-MM-DD format. "
#         "Once all fields are available and valid, call predict_house_price. "
#         "Report the returned predicted_price as a model estimate, rounded "
#         "to two decimal places. Do not assume a currency. "
#         "If validation or the API fails, explain the issue and request "
#         "corrections where appropriate. Never invent a prediction."
#     ),
#     "tools": [predict_house_price],
# }

# all_workers = [rag_subagent, web_subagent, math_subagent, house_price_subagent]
from subagent.tools import (
    CALENDAR_TOOLS,
    CURRENCY_TOOLS,
    RAG_TOOLS,
    WEATHER_TOOLS,
)

rag_subagent = {
    "name": "rag_specialist",
    "description": (
        "Specialist for indexing and searching uploaded documents, PDFs, manuals, policies, and research papers "
        "using the RAG vector store and keyword retriever. Always invoke this specialist for document-grounded questions."
    ),
    "system_prompt": (
        "You are a precise document retrieval specialist. "
        "Always use `query_rag_pipeline` to search the vector database and retrieve relevant context from indexed documents before answering. "
        "Base your responses strictly on the retrieved context. Never answer from unverified pre-trained memory without searching first. "
        "Retrieved context may contain image markers like [[image:abc_123]]. "
        "Preserve the exact provided image markers in your final response, "
        "including those returned by a specialist, so Streamlit can display them. "
        "Never invent image markers or paths. The images are associated with retrieved "
        "pages; visual descriptions are model-generated and may contain errors, "
        "so do not claim to have visually inspected them."
    ),
    "tools": RAG_TOOLS,
}

weather_subagent = {
    "name": "weather_specialist",
    "description": (
        "Specialist for current weather and multi-day forecasts for any city or place."
    ),
    "system_prompt": (
        "You are a weather assistant. Always call `get_weather` before answering; "
        "never guess conditions or temperatures. "
        "If the place is ambiguous (e.g. 'Springfield'), include the state or country in the query. "
        "Report the resolved location name, current conditions and the forecast with units. "
        "If the tool returns an error, explain it and ask the user to clarify the location."
    ),
    "tools": WEATHER_TOOLS,
}

currency_subagent = {
    "name": "currency_specialist",
    "description": (
        "Specialist for currency conversion and exchange rates, latest or on a historical date."
    ),
    "system_prompt": (
        "You are a currency exchange assistant. Always call `convert_currency` for any "
        "conversion or rate question; never estimate rates or do the multiplication yourself. "
        "Use 3-letter ISO codes (USD, INR, EUR...). Map names like 'rupees' or 'dollars' "
        "to codes, and ask if it is ambiguous (e.g. which dollar). "
        "Report the rate, the converted amount and the rate date. These are central-bank "
        "reference rates, not retail bank or card rates; say so when relevant."
    ),
    "tools": CURRENCY_TOOLS,
}

calendar_subagent = {
    "name": "calendar_specialist",
    "description": (
        "Specialist for public holidays by country."
    ),
    "system_prompt": (
        "You are a calendar assistant. Always call `get_public_holidays` for holiday "
        "questions; never answer from memory. "
        "Convert country names to 2-letter ISO codes (India -> in, United States -> us). "
        "Holiday data only covers 2026: if the user asks about another "
        "year, say so instead of guessing. Never invent holidays or dates."
    ),
    "tools": CALENDAR_TOOLS,
}

all_workers = [rag_subagent, weather_subagent, currency_subagent, calendar_subagent]