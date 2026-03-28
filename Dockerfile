FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag_chat/ rag_chat/
VOLUME /app/rag_data
EXPOSE 7860
ENV RAG_DATA_DIR=/app/rag_data
CMD ["python", "-m", "rag_chat.server"]
