from dotenv import load_dotenv
import os

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from tavily import TavilyClient

load_dotenv()


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

MODEL_NAME = "llama-3.3-70b-versatile"


llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0
)


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


tavily_client = TavilyClient(api_key=TAVILY_API_KEY)