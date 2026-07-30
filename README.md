# 🛡️ AI Travel Safety Assistant

An AI-powered travel safety chatbot that helps travelers stay safe by checking **real-time disaster alerts**, **weather forecasts**, and **safety guidelines** before and during travel. Built with **LangChain**, **LangGraph**, and **Streamlit**.

---

## 🎯 What It Does

The assistant works in two modes:

### 🧳 Planning a Trip
Tell the AI where you want to go. It will:
- **Search the web** for ongoing disasters, emergencies, or safety alerts at your destination
- **Check the 5-day weather forecast** to see if conditions are safe
- **Recall your personal context** (health issues, preferences) from long-term memory
- Give a **firm safety verdict** — if danger is found, it says **"DO NOT TRAVEL"**, no sugar-coating

### 📍 Already at Destination
Tell the AI where you currently are. It will:
- Do everything above, plus:
- Let you **upload government safety PDFs** or **paste advisory text** (SMS, WhatsApp alerts)
- Use **RAG (Retrieval Augmented Generation)** to answer your questions from those documents
- Provide **DO's and DON'Ts** for the specific disaster situation

### 💬 Conversational Chatbot
You can chat naturally with the AI:
- Say *"I have a cold"* → it remembers, and warns you against cold destinations later
- Say *"I have asthma"* → it flags destinations with poor air quality
- Ask follow-up questions — it maintains full conversation context

---

## 🏗️ Architecture

```
pepProject/
├── app.py                  # Streamlit chat UI (frontend)
├── config.py               # LLM, embeddings, API keys setup
├── tools.py                # 4 tools with @tool decorator (tool calling)
├── requirements.txt        # Python dependencies
├── .env                    # API keys (not committed to git)
│
├── graph/
│   └── graph.py            # LangGraph agent with tool-calling pattern
│
├── knowledge/
│   ├── memory.py           # Long-term memory (Chroma vector store)
│   └── rag.py              # RAG with MultiQueryRetriever + PDF/text ingestion
│
├── schemas/
│   ├── memory.py           # MemoryDecision Pydantic model
│   ├── risk.py             # RiskAssessment Pydantic model
│   └── location.py         # TravelLocation Pydantic model
│
└── chroma_db/              # Persistent vector store data (auto-created)
    ├── memory/             # Stored user memories
    └── rag/                # Indexed PDF/text documents
```

### LangGraph Flow

```
START → agent ←→ tools (loop until done)
      → save_memory → END
```

The **agent** node has the LLM with 4 tools bound. The LLM **decides which tools to call** based on the conversation. When it's done gathering info, it gives a final response, and the **save_memory** node extracts any important info to store for future conversations.

---

## 🔧 Key Technologies

| Technology | Purpose |
|---|---|
| **LangChain** | LLM orchestration, tool definitions, document processing |
| **LangGraph** | Agent graph with tool-calling loop |
| **Groq (Llama 3.3 70B)** | Fast LLM inference |
| **Tavily** | Real-time web search for disaster alerts |
| **OpenWeatherMap** | 5-day weather forecast API |
| **ChromaDB** | Vector store for RAG and long-term memory |
| **HuggingFace Embeddings** | Sentence embeddings (all-MiniLM-L6-v2) |
| **Streamlit** | Chat UI with sidebar controls |

---

## 📋 College Requirements Fulfilled

| Requirement | Implementation | File |
|---|---|---|
| **RAG** | MultiQueryRetriever on uploaded PDFs + pasted text, stored in ChromaDB | `knowledge/rag.py` |
| **Long-term Memory** | User info (health, preferences) saved to ChromaDB, retrieved on every query | `knowledge/memory.py` |
| **Tool Calling** | 4 tools with `@tool` decorator, LLM decides which to invoke via `bind_tools()` | `tools.py`, `graph/graph.py` |
| **MultiQueryRetriever** | Used for RAG document retrieval — generates multiple query variants for better recall | `knowledge/rag.py` |

---

## 🚀 How to Run

### Prerequisites

- **Python 3.11+** (tested with Python 3.11.15)
- **Conda** (Anaconda or Miniconda)
- API keys for: Groq, Tavily, OpenWeatherMap

### Step 1: Clone / Navigate to the project

```bash
cd C:\Users\sachi\Desktop\pepProject
```

### Step 2: Create and activate conda environment

```bash
conda create -n langgraph_env python=3.11 -y
conda activate langgraph_env
```

> **Note:** If `conda` is not recognized in CMD, open **Anaconda Prompt** instead, or use the full path:
> ```
> C:\Users\sachi\anaconda3\condabin\conda.bat activate langgraph_env
> ```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Set up API keys

Create a `.env` file in the project root with your keys:

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
OPENWEATHER_API_KEY=your_openweather_api_key_here
```

**Where to get keys:**
- **Groq**: [console.groq.com](https://console.groq.com) (free tier: 100K tokens/day)
- **Tavily**: [tavily.com](https://tavily.com) (free tier available)
- **OpenWeatherMap**: [openweathermap.org/api](https://openweathermap.org/api) (free tier available)

### Step 5: Run the app

```bash
streamlit run app.py
```

Or if conda isn't on PATH:

```bash
C:\Users\sachi\anaconda3\envs\langgraph_env\python.exe -m streamlit run app.py
```

The app will open at **http://localhost:8501**.

---

## 💡 Usage Examples

### Example 1: Planning a Safe Trip
1. Select **"🧳 I'm planning a trip"** in the sidebar
2. Type: *"I want to visit Manali"*
3. AI searches for disasters, checks weather, gives safety verdict

### Example 2: Health-Aware Advice
1. Type: *"I have a cold"*
2. Then ask: *"Should I go to Ladakh?"*
3. AI remembers your cold and warns against cold, high-altitude destinations

### Example 3: Disaster at Location
1. Select **"📍 I'm already at my destination"**
2. Type: *"I am in Sikkim"*
3. AI detects flood warnings and gives strict **"DO NOT TRAVEL"** with DO's and DON'Ts

### Example 4: Using RAG with PDF/Text
1. Upload a government disaster safety PDF in the sidebar
2. Or paste an SMS advisory in the **"Paste Safety Text"** section
3. Ask: *"What should I do during a flood?"*
4. AI retrieves relevant info from your uploaded documents

---

## ⚠️ Known Limitations

- **Groq free tier**: 100,000 tokens/day limit. Heavy usage may exhaust this.
- **Groq tool calling**: Occasionally fails with Llama 3.3 — the app has retry logic and fallback built in.
- **Weather data**: Uses OpenWeatherMap free tier (5-day forecast, 60 calls/min).
- **Web search**: Tavily free tier has limited daily searches.

---

## 📄 License

This is a college project for educational purposes.
