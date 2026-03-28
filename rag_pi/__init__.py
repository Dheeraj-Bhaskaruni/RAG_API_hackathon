"""
rag_pi — Local RAG for Raspberry Pi 5 + Hailo AI HAT+ 2.

Usage as SDK:
    from rag_pi import RAGChat
    bot = RAGChat()
    bot.add_file("schedule.csv")
    answer = bot.chat("When is Rohit working Thursday?")

Usage as server:
    python -m rag_pi.server
"""

from rag_pi.core import RAGChat

__version__ = "0.1.0"
__all__ = ["RAGChat"]
