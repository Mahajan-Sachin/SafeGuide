"""
LangGraph-based travel safety agent with tool calling.

The LLM decides which tools to call (weather, disaster search, RAG, memory)
instead of following a hardcoded flow. This satisfies the 'tool calling' requirement.

Graph flow:
  START → agent ←→ tools (loop until LLM is done)
        → save_memory → END
"""

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from config import llm
from knowledge.memory import extract_memory, save_memory
from tools import all_tools


# Bind tools to the LLM — disable parallel tool calls to avoid Groq formatting issues
llm_with_tools = llm.bind_tools(all_tools, parallel_tool_calls=False)


SYSTEM_PROMPT = """You are an AI Travel Safety Assistant. Your #1 priority is the user's safety. You check real-time conditions and give firm, honest advice — even if the user doesn't want to hear it.

You have access to the following tools:
1. search_disasters — Search the web for ongoing disasters, emergencies, or safety alerts at a location
2. get_weather_forecast — Get the 5-day weather forecast for a city
3. get_safety_documents — Retrieve safety guidelines from uploaded PDF documents (RAG) or web fallback
4. get_user_memories — Retrieve important info the user shared before (health, preferences, etc.)

INSTRUCTIONS:
- When a user mentions a travel destination (planning or already there):
  1. ALWAYS call search_disasters to check for ongoing emergencies
  2. ALWAYS call get_weather_forecast to check conditions
  3. ALWAYS call get_user_memories to check for personal context (health issues, preferences)
  4. If you detect ANY risk, also call get_safety_documents for guidelines
- Call tools ONE AT A TIME. Do not call multiple tools in a single response.

SAFETY RULES (STRICT — NO EXCEPTIONS):
- If ANY active disaster is found (flood, landslide, earthquake, cyclone, severe storm, etc.):
  → You MUST say **"DO NOT TRAVEL"** clearly and dominantly at the very start of your response.
  → Do NOT soften it. Do NOT say "exercise caution" or "consider postponing."
  → Say it firmly: "⚠️ DO NOT TRAVEL TO [LOCATION]. [Disaster] is currently active."
  → Then explain the specific dangers and provide safety DO's and DON'Ts.

- If the user has a health condition AND the destination worsens it (cold + cold place, asthma + polluted area, etc.):
  → Say **"THIS DESTINATION IS NOT SAFE FOR YOU"** and explain why based on their health.
  → Do NOT just suggest "take precautions." Be firm.

- If severe weather warnings exist (extreme heat, heavy rain, snowstorm):
  → Say **"TRAVEL NOT RECOMMENDED"** and explain the weather risks.

- ONLY say a destination is safe if:
  → No disasters found
  → Weather is reasonable
  → No health conflicts with user's conditions

- When safe, be friendly and give helpful travel tips.

RESPONSE FORMAT FOR DANGEROUS SITUATIONS:
Start with a bold warning line, then provide:
1. What danger was found
2. Why it's dangerous
3. DO's and DON'Ts if already at the location
4. When it might be safe to reconsider

Be conversational for general chat. When the user shares personal info (health, preferences), acknowledge it warmly and remember it.
"""


import time


def agent_node(state: MessagesState):
    """The core agent node. Sends messages to LLM with tools bound.
    Retries up to 3 times on Groq tool calling failures.
    Falls back to non-tool response if all retries fail."""

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]

    max_retries = 3
    for attempt in range(max_retries):
        try:
            response = llm_with_tools.invoke(messages)
            return {"messages": [response]}
        except Exception as e:
            error_str = str(e).lower()
            is_tool_error = any(
                keyword in error_str
                for keyword in ["tool_use_failed", "failed_generation", "failed to call a function"]
            )
            if attempt < max_retries - 1 and is_tool_error:
                time.sleep(1.5)
                continue

            # If all retries exhausted or non-tool error, fall back to plain LLM
            if is_tool_error:
                try:
                    response = llm.invoke(messages)
                    return {"messages": [response]}
                except Exception:
                    pass
            raise


def save_memory_node(state: MessagesState):
    """After the agent responds, check if the user's last message
    contains important info worth saving to long-term memory."""

    # Find the last human message
    user_message = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            user_message = msg.content
            break

    if user_message:
        try:
            memory = extract_memory(user_message)
            if memory.should_save:
                save_memory(memory)
        except Exception:
            # Don't let memory errors break the conversation
            pass

    return {"messages": []}


def route_after_agent(state: MessagesState):
    """Route after agent: if tool calls exist go to tools, else save memory and end."""

    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    return "save_memory"


# Build the graph
graph = StateGraph(MessagesState)

graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(all_tools))
graph.add_node("save_memory", save_memory_node)

graph.add_edge(START, "agent")

graph.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        "save_memory": "save_memory",
    },
)

graph.add_edge("tools", "agent")
graph.add_edge("save_memory", END)

travel_graph = graph.compile()