import json
import os
from datetime import datetime
from typing import List, Dict, Any

class ChatMemory:
    def __init__(self, max_context: int = 5):
        """Keep only recent context in memory (no file saving)."""
        self.history: List[Dict[str, Any]] = []
        self.max_context = max_context

    def clear(self) -> None:
        self.history = []

    def add(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > self.max_context:
            self.history = self.history[-self.max_context:]

    def get_history(self) -> List[Dict[str, Any]]:
        return self.history

    def get_recent_context(self, n: int = 3) -> List[Dict[str, Any]]:
        return self.history[-n:] if self.history else []
