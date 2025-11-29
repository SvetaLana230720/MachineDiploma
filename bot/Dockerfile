FROM python:3.12-slim

WORKDIR /app

COPY bot/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY bot /app/bot
COPY tests/images /app/assets

ENV GATEWAY_URL=http://gateway:8000

CMD ["python", "-m", "bot.bot"]
