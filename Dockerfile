FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the tokenizer now so the running container needs no network for it.
RUN python -c "import tiktoken; tiktoken.get_encoding('cl100k_base')" \
    && chmod -R a+rX /opt/tiktoken-cache

COPY main.py zendesk.py converter.py sync.py ./

# Run as a normal user. The job writes its temporary Markdown to /app/articles.
RUN useradd --create-home --uid 10001 app && chown app /app
USER app

ENTRYPOINT ["python", "main.py"]
