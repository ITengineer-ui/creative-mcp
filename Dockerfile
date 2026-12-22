FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY . .
RUN pip install .
RUN mkdir -p /out && chown app:app /out
ENV CREATIVE_OUT=/out PEOPLE_DIR=/data/people
USER app
VOLUME /out
CMD ["creative-mcp"]
