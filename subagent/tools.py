# import os
# from langchain_core.tools import tool
# from langchain_tavily import TavilySearch
# from dotenv import load_dotenv
# from rag.service import get_rag_service
# import base64
# import mimetypes
# import re
# from pathlib import Path

# from rag.service import get_rag_service, resolve_image

# load_dotenv()

# rag_service = get_rag_service()

# _tavily_instance = TavilySearch(
#     max_results=3,
#     tavily_api_key=os.getenv("tavily_key") 
# )

# @tool
# def calculate_expression(expression: str) -> str:
#     """Evaluates a mathematical expression or formula (e.g., '1250 * 0.18 + 45')."""
#     print("calc called")
#     try:
#         allowed_globals = {"__builtins__": {}}
#         result = eval(expression, allowed_globals, {})
#         return f"Calculation Result: {result}"
#     except Exception as e:
#         return f"Error evaluating math expression: {str(e)}"

# @tool
# def web_search_tool(query: str) -> str:
    
#     """Search the live web for current public information, news, or external data."""
#     print("web_search_called")
#     try:
#         #time range added for live results
#         result = _tavily_instance.invoke({
#             "query": f"{query}", 
#             "search_depth": "advanced",
#             "time_range": "month"
#         })
#         return str(result)
#     except Exception as e:
#         return f"Error executing web search: {str(e)}"

# @tool
# def query_rag_pipeline(query: str) -> list[dict]:
#     """Search indexed documents and return text with associated figures."""
#     context = get_rag_service().retrieve(query)
#     blocks = [{"type": "text", "text": context}]

#     image_ids = list(dict.fromkeys(
#         re.findall(r"\[\[image:([a-f0-9]{16}_[1-9]\d*)\]\]", context)
#     ))

#     for image_id in image_ids[:3]:
#         image = resolve_image(image_id)

#         if image:
#             path = Path(image["path"])
#             mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"

#             blocks.append({
#                 "type": "image",
#                 "base64": base64.b64encode(path.read_bytes()).decode(),
#                 "mime_type": mime_type,
#             })

#     return blocks

# @tool
# def index_document_tool(file_path: str) -> str:
#     """Indexes a local file (from uploads/ or root) into the vector database."""
#     print("index_doc_called")
#     return rag_service.index_file(file_path)
import base64
import logging
import mimetypes
import re
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.config import get_config

from rag.service import get_rag_service, resolve_image

load_dotenv()

HTTP_TIMEOUT = 15.0
logger = logging.getLogger(__name__)

OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FRANKFURTER_URL = "https://api.frankfurter.dev/v2"
CALDAYS_URL = "https://caldays.com/api"

# WMO weather codes used by Open-Meteo.
WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall",
    77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


HTTP_HEADERS = {
    # Some free APIs reject requests without a normal User-Agent.
    "User-Agent": "Mozilla/5.0 (compatible; DeepAgentDemo/1.0)",
    "Accept": "application/json",
}


def _get_json(url: str, params: Optional[dict] = None, retries: int = 1):
    """GET a URL and return parsed JSON, retrying once on network/5xx errors."""
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS, follow_redirects=True) as client:
                response = client.get(url, params=params)
                response.raise_for_status()
                return response.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code < 500 or attempt == retries:
                raise
        except httpx.RequestError:
            if attempt == retries:
                raise


def _http_error(e: httpx.HTTPStatusError) -> str:
    try:
        detail = e.response.json().get("message", e.response.text)
    except Exception:
        detail = e.response.text
    return f"HTTP {e.response.status_code}: {detail[:300]}"


# ---------------------------------------------------------------------------
# 1. RAG
# ---------------------------------------------------------------------------

def _current_user() -> Optional[str]:
    """Visitor ID passed by the API in config['configurable']['user_id']."""
    try:
        return get_config().get("configurable", {}).get("user_id")
    except RuntimeError:  # called outside a graph run
        return None


@tool
def query_rag_pipeline(query: str) -> list[dict]:
    """Search indexed documents and return text with associated figures."""
    context = get_rag_service().retrieve(query, owner=_current_user())
    blocks = [{"type": "text", "text": context}]

    image_ids = list(dict.fromkeys(
        re.findall(r"\[\[image:([a-f0-9]{16}_[1-9]\d*)\]\]", context)
    ))

    for image_id in image_ids[:3]:
        image = resolve_image(image_id)

        if image:
            path = Path(image["path"])
            mime_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"

            blocks.append({
                "type": "image",
                "base64": base64.b64encode(path.read_bytes()).decode(),
                "mime_type": mime_type,
            })

    return blocks


@tool
def index_document_tool(file_path: str) -> str:
    """Indexes a local file (from uploads/ or root) into the vector database."""
    print("index_doc_called")
    user = _current_user()
    if user:
        return get_rag_service().index_file(file_path, owner=user)
    return get_rag_service().index_file(file_path)


# ---------------------------------------------------------------------------
# 2. Weather (Open-Meteo, no API key)
# ---------------------------------------------------------------------------

@tool
def get_weather(location: str, forecast_days: int = 3) -> dict:
    """Get current weather and a daily forecast for a place.

    Args:
        location: City or place name, optionally with country,
            e.g. "Delhi", "Paris, France", "Austin, TX".
        forecast_days: Number of forecast days, 1 to 16 (default 3).
    """
    print("weather_called")
    forecast_days = max(1, min(int(forecast_days), 16))

    try:
        geo = _get_json(
            OPEN_METEO_GEOCODE_URL,
            {"name": location, "count": 1, "language": "en", "format": "json"},
        )
        results = geo.get("results") or []
        if not results:
            return {"error": f"Location not found: {location!r}"}
        place = results[0]

        data = _get_json(
            OPEN_METEO_FORECAST_URL,
            {
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,precipitation,weather_code,"
                    "wind_speed_10m"
                ),
                "daily": (
                    "weather_code,temperature_2m_max,temperature_2m_min,"
                    "precipitation_sum,precipitation_probability_max"
                ),
                "timezone": "auto",
                "forecast_days": forecast_days,
            },
        )
    except httpx.HTTPStatusError as e:
        return {"error": f"Weather API failed: {_http_error(e)}"}
    except Exception as e:
        return {"error": f"Weather API failed: {e}"}

    current = data.get("current", {})
    daily = data.get("daily", {})

    forecast = [
        {
            "date": day,
            "condition": WEATHER_CODES.get(daily["weather_code"][i], "Unknown"),
            "temp_max": daily["temperature_2m_max"][i],
            "temp_min": daily["temperature_2m_min"][i],
            "precipitation_mm": daily["precipitation_sum"][i],
            "precipitation_probability_pct":
                daily["precipitation_probability_max"][i],
        }
        for i, day in enumerate(daily.get("time", []))
    ]

    return {
        "location": ", ".join(
            p for p in (place.get("name"), place.get("admin1"),
                        place.get("country")) if p
        ),
        "timezone": data.get("timezone"),
        "units": data.get("current_units", {}),
        "current": {
            "time": current.get("time"),
            "condition": WEATHER_CODES.get(current.get("weather_code"), "Unknown"),
            "temperature": current.get("temperature_2m"),
            "feels_like": current.get("apparent_temperature"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
        },
        "forecast": forecast,
    }


# ---------------------------------------------------------------------------
# 3. Currency exchange (Frankfurter v2, no API key)
# ---------------------------------------------------------------------------

@tool
def convert_currency(
    amount: float,
    from_currency: str,
    to_currency: str,
    date: Optional[str] = None,
) -> dict:
    """Convert an amount between currencies using official reference rates.

    Args:
        amount: Amount to convert, e.g. 100.
        from_currency: 3-letter ISO code to convert from, e.g. "USD".
        to_currency: 3-letter ISO code to convert to, e.g. "INR".
        date: Optional historical date in YYYY-MM-DD. Omit for latest rate.
    """
    print("currency_called")
    base = from_currency.strip().upper()
    quote = to_currency.strip().upper()

    if base == quote:
        return {"amount": amount, "from": base, "to": quote,
                "rate": 1.0, "converted_amount": round(amount, 2)}

    params = {"base": base, "quotes": quote}
    if date:
        params["date"] = date

    try:
        data = _get_json(f"{FRANKFURTER_URL}/rates", params)
    except httpx.HTTPStatusError as e:
        return {"error": f"Exchange-rate API failed: {_http_error(e)}"}
    except Exception as e:
        return {"error": f"Exchange-rate API failed: {e}"}

    # v2 returns a list like [{"date","base","quote","rate"}].
    rows = data if isinstance(data, list) else [data]
    match = next((r for r in rows if r.get("quote") == quote), None)
    if not match or match.get("rate") is None:
        return {"error": f"No rate found for {base} -> {quote}."}

    rate = float(match["rate"])
    return {
        "amount": amount,
        "from": base,
        "to": quote,
        "rate": rate,
        "converted_amount": round(amount * rate, 2),
        "rate_date": match.get("date"),
        "source": "Frankfurter (central bank reference rates)",
    }


# ---------------------------------------------------------------------------
# 4. Calendar (caldays, no API key; data covers 2026 only)
# ---------------------------------------------------------------------------

def _filter_by_month(items: list, key: str, month: Optional[int]) -> list:
    if not month:
        return items
    return [i for i in items if int(i.get(key, "0000-00")[5:7]) == int(month)]


NAGER_URL = "https://date.nager.at/api/v3/PublicHolidays"

# Common country names the LLM may pass instead of ISO codes.
COUNTRY_CODES = {
    "india": "in", "united states": "us", "usa": "us", "us": "us", "america": "us",
    "united kingdom": "gb", "uk": "gb", "britain": "gb", "england": "gb",
    "germany": "de", "france": "fr", "japan": "jp", "china": "cn", "canada": "ca",
    "australia": "au", "brazil": "br", "spain": "es", "italy": "it", "mexico": "mx",
    "netherlands": "nl", "singapore": "sg", "south africa": "za", "russia": "ru",
    "uae": "ae", "united arab emirates": "ae", "pakistan": "pk", "bangladesh": "bd",
    "nepal": "np", "sri lanka": "lk", "ireland": "ie", "new zealand": "nz",
}


def _country_code(value: str) -> str:
    v = value.strip().lower().replace(".", "")
    return COUNTRY_CODES.get(v, v)


@tool
def get_public_holidays(country_code: str, month: Optional[int] = None) -> dict:
    """Get public holidays for a country (2026 data).

    Args:
        country_code: 2-letter ISO country code, e.g. "in", "us", "gb"
            (common country names like "India" also work).
        month: Optional month number 1-12 to filter results.
    """
    cc = _country_code(country_code)
    errors = []

    # Primary: caldays (good coverage incl. India). Fallback: Nager.Date.
    try:
        data = _get_json(f"{CALDAYS_URL}/holidays/{cc}")
        holidays = _filter_by_month(data.get("holidays", []), "date", month)
        return {
            "country": data.get("country", cc.upper()),
            "year": data.get("year"),
            "count": len(holidays),
            "holidays": holidays,
            "source": "caldays.com (CC BY 4.0)",
        }
    except httpx.HTTPStatusError as e:
        errors.append(f"caldays {_http_error(e)}")
    except Exception as e:
        errors.append(f"caldays {type(e).__name__}: {e}")

    try:
        with httpx.Client(timeout=HTTP_TIMEOUT, headers=HTTP_HEADERS) as client:
            response = client.get(f"{NAGER_URL}/2026/{cc.upper()}")
        if response.status_code == 200 and response.content:
            rows = [{"date": h["date"], "name": h["name"]} for h in response.json()]
            holidays = _filter_by_month(rows, "date", month)
            return {
                "country": cc.upper(),
                "year": 2026,
                "count": len(holidays),
                "holidays": holidays,
                "source": "date.nager.at",
            }
        errors.append(f"nager HTTP {response.status_code} (no data)")
    except Exception as e:
        errors.append(f"nager {type(e).__name__}: {e}")

    logger.warning("Holiday lookup failed for %r: %s", country_code, "; ".join(errors))
    return {"error": f"Holiday data unavailable for {country_code!r}: {'; '.join(errors)}"}


# Grouped for workers.py / orchestrator.py
RAG_TOOLS = [query_rag_pipeline, index_document_tool]
WEATHER_TOOLS = [get_weather]
CURRENCY_TOOLS = [convert_currency]
CALENDAR_TOOLS = [get_public_holidays]
ALL_TOOLS = RAG_TOOLS + WEATHER_TOOLS + CURRENCY_TOOLS + CALENDAR_TOOLS