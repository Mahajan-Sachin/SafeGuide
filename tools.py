"""
Tools for the Travel Safety AI Assistant.

Each tool is decorated with @tool so the LLM can decide when to call them.
This satisfies the 'tool calling' requirement.
"""

import requests
from langchain_core.tools import tool

from config import tavily_client, WEATHER_API_KEY
from knowledge.rag import retrieve_documents
from knowledge.memory import retrieve_memory


@tool
def search_disasters(location: str) -> str:
    """Search the web for ongoing disasters, emergencies, safety alerts,
    or dangerous conditions at a specific location. Use this whenever
    a user mentions a travel destination to check if it is safe."""

    query = f"current disasters emergencies safety alerts warnings {location}"

    results = tavily_client.search(query=query, max_results=5)

    if not results.get("results"):
        return f"No disaster or safety alerts found for {location}."

    summaries = []
    for r in results["results"]:
        summaries.append(f"- {r['title']}: {r['content'][:300]}")

    return f"Disaster/safety search results for {location}:\n" + "\n".join(summaries)


@tool
def get_weather_forecast(city: str) -> str:
    """Get the 5-day weather forecast for a city. Use this to check
    upcoming weather conditions before or during travel."""

    url = "https://api.openweathermap.org/data/2.5/forecast"

    params = {
        "q": city,
        "appid": WEATHER_API_KEY,
        "units": "metric",
        "cnt": 16,  # ~2 days of 3-hour intervals
    }

    response = requests.get(url, params=params)
    data = response.json()

    if data.get("cod") != "200":
        return f"Could not fetch weather for {city}: {data.get('message', 'Unknown error')}"

    city_name = data["city"]["name"]

    forecasts = []
    for item in data["list"]:
        dt = item["dt_txt"]
        temp = item["main"]["temp"]
        feels = item["main"]["feels_like"]
        humidity = item["main"]["humidity"]
        weather = item["weather"][0]["description"]
        wind = item["wind"]["speed"]

        forecasts.append(
            f"  {dt}: {weather}, {temp}°C (feels {feels}°C), "
            f"humidity {humidity}%, wind {wind} m/s"
        )

    return (
        f"Weather forecast for {city_name}:\n"
        + "\n".join(forecasts)
    )


@tool
def get_safety_documents(query: str) -> str:
    """Retrieve safety guidelines and information from uploaded PDF documents
    using RAG (Retrieval Augmented Generation). Use this when there is a
    disaster risk and the user may benefit from safety guidelines.
    If no uploaded documents are found, automatically searches the web
    for safety guidelines as a fallback."""

    docs = retrieve_documents(query)

    if not docs:
        # Fallback: search the web for safety guidelines
        try:
            results = tavily_client.search(
                query=f"safety guidelines what to do during {query}",
                max_results=3,
            )

            if results.get("results"):
                summaries = []
                for r in results["results"]:
                    summaries.append(f"- {r['title']}: {r['content'][:400]}")

                return (
                    "No uploaded PDFs found. Falling back to web search for safety guidelines:\n"
                    + "\n".join(summaries)
                )
        except Exception:
            pass

        return "No safety documents or web results found for this query."

    contents = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "Unknown")
        contents.append(f"[Document {i} from {source}]:\n{doc.page_content}")

    return "Safety documents retrieved:\n\n" + "\n\n".join(contents)


@tool
def get_user_memories(query: str) -> str:
    """Retrieve important information the user has shared in previous
    conversations — such as health conditions, travel preferences,
    allergies, or past trip details. Always check this for personal context."""

    memories = retrieve_memory(query, k=5)

    if not memories:
        return "No relevant memories found for this user."

    items = []
    for mem in memories:
        category = mem.metadata.get("category", "General")
        items.append(f"- [{category}] {mem.page_content}")

    return "User memories:\n" + "\n".join(items)


# List of all tools for the agent
all_tools = [
    search_disasters,
    get_weather_forecast,
    get_safety_documents,
    get_user_memories,
]
