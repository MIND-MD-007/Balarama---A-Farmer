import requests
from typing import List, Dict
import streamlit as st

# Constants
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/generate"
DEFAULT_TIMEOUT = 60

# Error messages
CONNECTION_ERROR_MSG = """⚠️ Cannot connect to Ollama. Please:
1. Check if Ollama is running (ollama serve)
2. Ensure model is downloaded (ollama pull llama2)
3. Try again in a few seconds"""
TIMEOUT_ERROR_MSG = "⚠️ Response took too long. Please try again."
EMPTY_RESPONSE_MSG = "⚠️ Received empty response from LLM"

@st.cache_data(ttl=300)
def query_llama(messages: List[Dict[str, str]], model: str = "llama3.1") -> str:
    """Query Ollama v0.11.x using /api/generate"""
    try:
        # Flatten messages into a single prompt
        prompt = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in messages])
        prompt += "\nAssistant:"

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.92,
                    "top_k": 40,
                    "repeat_penalty": 1.05,
                    "num_ctx": 3072,
                    "num_predict": 512,
                    "stop": ["\nUser:", "\nAssistant:"]
                }
            },
            timeout=DEFAULT_TIMEOUT
        )
        response.raise_for_status()
        content = response.json().get("response", "").strip()
        return content if content else EMPTY_RESPONSE_MSG

    except requests.exceptions.ConnectionError:
        return CONNECTION_ERROR_MSG
    except requests.exceptions.Timeout:
        return TIMEOUT_ERROR_MSG
    except requests.exceptions.RequestException as e:
        return f"⚠️ Request Error: {str(e)}"
    except Exception as e:
        return f"⚠️ Error: {str(e)}"
    """Stream response from Ollama for faster user feedback"""
    """Stream response from Ollama for faster user feedback"""
import json  # make sure this is imported at top

def stream_llama(messages: List[Dict[str, str]], model: str = "llama3.1"):
    """Stream response from Ollama for faster user feedback"""
    try:
        prompt = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in messages])
        prompt += "\nAssistant:"

        with requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "prompt": prompt,
                "stream": True,
                "options": {
                    "temperature": 0.3,
                    "top_p": 0.92,
                    "top_k": 40,
                    "repeat_penalty": 1.05,
                    "num_ctx": 3072,
                    "num_predict": 512,
                    "stop": ["\nUser:", "\nAssistant:"]
                }
            },
            stream=True,
            timeout=DEFAULT_TIMEOUT
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line.decode("utf-8"))
                if "response" in data:
                    yield data["response"]
                if data.get("done"):
                    break
    except Exception as e:
        yield f"⚠️ Error: {str(e)}"
