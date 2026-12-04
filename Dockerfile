FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY frontend.html .

EXPOSE 8000

# API keys can be set via env vars for private use,
# or left empty for "bring your own key" hosted mode
ENV ANTHROPIC_API_KEY=""
ENV ELEVENLABS_API_KEY=""
ENV DEEPGRAM_API_KEY=""

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
