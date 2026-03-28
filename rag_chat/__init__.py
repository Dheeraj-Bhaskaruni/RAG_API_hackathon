"""
rag_chat — Local RAG with hybrid structured + semantic routing.

Usage as SDK:
    from rag_chat import RAGChat
    bot = RAGChat()
    bot.add_file("schedule.csv")
    bot.add_file("handbook.pdf")
    answer = bot.chat("When is Rohit working Thursday?")

Usage as server:
    python -m rag_chat.server
"""

from rag_chat.core import RAGChat

__version__ = "0.1.0"
__all__ = ["RAGChat"]
