FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv/rag
RUN groupadd --system rag && useradd --system --gid rag --home-dir /srv/rag rag
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY --chown=rag:rag app app
COPY --chown=rag:rag migrations migrations
COPY --chown=rag:rag alembic.ini .
USER rag
EXPOSE 8000
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
