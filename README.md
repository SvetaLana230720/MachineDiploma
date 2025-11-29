# Sveta

## Запуск локально

Единая точка входа: `python dev.py <service>`

- `python dev.py gateway` — API (FastAPI, uvicorn).
- `python dev.py bot` — телеграм-бот. Требует `TELEGRAM_BOT_TOKEN` и опционально `GATEWAY_URL`.
- `python dev.py agent --pair-code DEVTEST` — агент на Raspberry Pi, читает конфиг из `edge/config.yaml`.
- `python dev.py all` — запустить всё сразу (агент стартует только если найден конфиг).

Параметры: `--gateway-host`, `--gateway-port`, `--bot-token`, `--agent-config`.
Для агента можно передать `--pair-code` (запишет в конфиг и перепривяжет устройство).

Лаунчер автоматически использует `.venv/bin/python`, если виртуальное окружение создано в корне. Иначе — текущий `python`. Перед запуском создайте окружение и установите зависимости:

```
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
```

## Gateway в Docker

Собрать образ (из корня):

```
docker build -f gateway/Dockerfile -t gateway .
```

Запустить:

```
docker run -d --name gateway -p 8000:8000 gateway
```

Перезапустить:
```
docker stop gateway && docker rm gateway
docker build -f gateway/Dockerfile -t gateway .
docker run -d --name gateway -p 8000:8000 gateway
```

## Postgres и docker-compose

- По умолчанию Gateway использует `DATABASE_URL` (дефолт: SQLite `sqlite:///./gateway.db`). Для Postgres задайте, например: `DATABASE_URL=postgresql+psycopg2://sveta:sveta@localhost:5432/sveta`.
- Готовый `docker-compose.yml` поднимает Postgres, gateway, Kafka (confluentinc/cp-kafka:7.5.3 + cp-zookeeper:7.5.3) и Redis:
  ```
  docker compose up --build
  ```
  Gateway будет доступен на `http://localhost:8001`, база — `localhost:55432` (user/db/pass: `sveta`). Порты можно менять в `docker-compose.yml`, если заняты.
  Kafka поднимается на `localhost:9092` (внутренний listener `kafka:9092`), для клиентов с хоста доступен `localhost:9094` (advertised EXTERNAL). `KAFKA_BROKER` уже прописан для gateway.
  Redis на `localhost:6380` (внутри 6379), переменная `REDIS_URL` прописана для gateway. При конфликте порта поменяйте маппинг в compose.
  Бот поднимается отдельным контейнером (использует `TELEGRAM_BOT_TOKEN` из окружения и `GATEWAY_URL=http://gateway:8000` внутри сети compose).

## Переменные окружения (бот, общий запуск)

- Скопируйте `.env.example` в `.env` и заполните `TELEGRAM_BOT_TOKEN`, при необходимости `GATEWAY_URL`.
- Лаунчер `dev.py` автоматически подхватывает `.env` (через `python-dotenv`, уже в зависимостях).
- Запуск бота: `python dev.py bot` (если `.env` в корне) или `TELEGRAM_BOT_TOKEN=... GATEWAY_URL=... python dev.py bot`.

## Тесты

Установить зависимости: `pip install -r requirements-dev.txt` (для агента нужны `ultralytics` и `onnxruntime`, уже перечислены в `edge/requirements.txt`)

Запуск: `pytest`

## Полезные файлы

- `edge/agent.py` — агент для съёмки, инференса и отправки показаний.
- `gateway/main.py` — API для кодов привязки, устройств, показаний и снимков (SQLite/Postgres через SQLAlchemy).
- `bot/bot.py` — телеграм-бот: выдаёт коды, показывает устройства и последние показания, умеет /snapshot и /set_interval.
- `dev.py` — единый лаунчер.
