import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl:free")
BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

# A local server such as Ollama ignores the key, so never send it the real one
LOCAL = "localhost" in BASE_URL or "127.0.0.1" in BASE_URL

_client = None


def ask(prompt):

    global _client

    # Created on first use, so a missing key gives a readable error in the app
    if _client is None:

        # LLM_API_KEY is for any other provider, such as Groq
        api_key = "ollama" if LOCAL else (
            os.getenv("LLM_API_KEY") or os.getenv("OPENROUTER_API_KEY")
        )

        if not api_key:
            raise RuntimeError("No API key. Add LLM_API_KEY to the .env file.")

        _client = ChatOpenAI(
            model=MODEL,
            api_key=api_key,
            base_url=BASE_URL,
            temperature=0,
            timeout=600 if LOCAL else 120,
            max_retries=8
        )

    content = _client.invoke([HumanMessage(content=prompt)]).content

    if not content or not content.strip():
        raise RuntimeError(f"The model {MODEL} returned an empty response. Try again.")

    return content
