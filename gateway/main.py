import html
import json
import os
import secrets
import string
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, ConfigDict
from sqlalchemy import Column, Float, ForeignKey, Integer, String, Text, create_engine, select, text
from sqlalchemy.orm import Session, declarative_base, sessionmaker
try:
    from kafka import KafkaProducer  # type: ignore
except Exception:
    KafkaProducer = None
try:
    import redis  # type: ignore
except Exception:
    redis = None

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./gateway.db")
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "./snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
CONNECT_ARGS = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=CONNECT_ARGS, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()
KAFKA_BROKER = os.getenv("KAFKA_BROKER")
KAFKA_TOPIC_SNAPSHOT = os.getenv("KAFKA_TOPIC_SNAPSHOT", "snapshots")
producer = None
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
redis_client = None


class User(Base):
    __tablename__ = "users"
    telegram_id = Column(String, primary_key=True, index=True)
    telegram_username = Column(String, nullable=True)


class PairCode(Base):
    __tablename__ = "pair_codes"
    code = Column(String, primary_key=True, index=True)
    telegram_id = Column(String, ForeignKey("users.telegram_id"))
    created_at = Column(Integer, default=lambda: int(time.time()))
    friendly_name = Column(String, nullable=True)


class PairCodeClaim(Base):
    __tablename__ = "pair_code_claims"
    code = Column(String, primary_key=True, index=True)
    device_id = Column(String, ForeignKey("devices.id"))
    telegram_id = Column(String, ForeignKey("users.telegram_id"))
    claimed_at = Column(Integer, default=lambda: int(time.time()))
    friendly_name = Column(String, nullable=True)


class Device(Base):
    __tablename__ = "devices"
    id = Column(String, primary_key=True, index=True)
    owner_telegram_id = Column(String, ForeignKey("users.telegram_id"))
    token = Column(String, index=True)
    pair_code = Column(String, nullable=True)
    hw_uid = Column(String, nullable=True)
    friendly_name = Column(String, nullable=True)
    capture_interval_s = Column(Integer, nullable=True)


class Reading(Base):
    __tablename__ = "readings"
    id = Column(String, primary_key=True, index=True)
    device_id = Column(String, ForeignKey("devices.id"))
    value = Column(Float)
    timestamp = Column(Integer, default=lambda: int(time.time()))
    image_url = Column(String, nullable=True)


class SnapshotRequest(Base):
    __tablename__ = "snapshot_requests"
    device_id = Column(String, ForeignKey("devices.id"), primary_key=True)
    requested_at = Column(Integer, default=lambda: int(time.time()))


class Snapshot(Base):
    __tablename__ = "snapshots"
    device_id = Column(String, ForeignKey("devices.id"), primary_key=True, index=True)
    value = Column(Float, nullable=True)
    timestamp = Column(Integer, default=lambda: int(time.time()))
    image_b64 = Column(Text)
    file_path = Column(String, nullable=True)


Base.metadata.create_all(bind=engine)
def column_exists(table: str, column: str) -> bool:
    if engine.url.get_backend_name() == "sqlite":
        with engine.connect() as conn:
            res = conn.execute(text(f"PRAGMA table_info('{table}')"))
            cols = [row[1] for row in res.fetchall()]
            return column in cols
    else:
        with engine.connect() as conn:
            res = conn.execute(
                text(
                    """
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name=:t AND column_name=:c
                    """
                ),
                {"t": table, "c": column},
            )
            return res.first() is not None


def migrate_schema():
    with engine.begin() as conn:
        if not column_exists("devices", "pair_code"):
            conn.execute(text("ALTER TABLE devices ADD COLUMN pair_code TEXT"))
        if not column_exists("devices", "friendly_name"):
            conn.execute(text("ALTER TABLE devices ADD COLUMN friendly_name TEXT"))
        if not column_exists("devices", "capture_interval_s"):
            conn.execute(text("ALTER TABLE devices ADD COLUMN capture_interval_s INTEGER"))
        if not column_exists("pair_codes", "friendly_name"):
            conn.execute(text("ALTER TABLE pair_codes ADD COLUMN friendly_name TEXT"))
        if not column_exists("pair_code_claims", "friendly_name"):
            conn.execute(text("ALTER TABLE pair_code_claims ADD COLUMN friendly_name TEXT"))
        if not column_exists("snapshots", "file_path"):
            conn.execute(text("ALTER TABLE snapshots ADD COLUMN file_path TEXT"))


migrate_schema()

app = FastAPI(title="Gateway API", version="0.1.0")

ROUTES = [
    {"name": "create_pair_code", "method": "POST", "path": "/api/pair-codes", "description": "Создать код привязки для пользователя Telegram"},
    {"name": "pair_device", "method": "POST", "path": "/api/devices/pair", "description": "Привязать устройство по коду и получить токен"},
    {"name": "list_devices", "method": "GET", "path": "/api/devices?telegram_id=<id>", "description": "Список устройств пользователя"},
    {"name": "create_reading", "method": "POST", "path": "/api/readings", "description": "Отправка показаний (Bearer токен устройства)"},
    {"name": "list_readings", "method": "GET", "path": "/api/readings?device_id=<id>&limit=<n>", "description": "Получение последних показаний устройства"},
    {"name": "pair_code_status", "method": "GET", "path": "/api/pair-codes/{code}", "description": "Статус кода (pending/paired)"},
    {"name": "device_config", "method": "GET", "path": "/api/devices/{device_id}/config", "description": "Конфиг устройства (интервал съёмки)"},
    {"name": "snapshot_request", "method": "POST", "path": "/api/devices/{device_id}/snapshot-request", "description": "Запросить фото с устройства"},
    {"name": "last_snapshot", "method": "GET", "path": "/api/devices/{device_id}/snapshot", "description": "Последний снимок устройства"},
]


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_producer():
    global producer
    if producer is not None:
        return producer
    if KAFKA_BROKER and KafkaProducer:
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BROKER.split(","),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            )
        except Exception:
            producer = None
    return producer


def get_redis():
    global redis_client
    if redis_client is not None:
        return redis_client
    if redis is None:
        return None
    try:
        redis_client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        redis_client.ping()
    except Exception:
        redis_client = None
    return redis_client


@app.get("/", include_in_schema=False, response_class=HTMLResponse)
def landing() -> HTMLResponse:
    rows = "".join(
        f"<tr><td><code>{html.escape(route['method'])}</code></td>"
        f"<td><code>{html.escape(route['path'])}</code></td>"
        f"<td>{html.escape(route['description'])}</td></tr>"
        for route in ROUTES
    )
    content = f"""
    <!doctype html>
    <html lang="ru">
    <head>
      <meta charset="utf-8">
      <title>Gateway API</title>
      <style>
        body {{ font-family: Arial, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }}
        .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:20px; box-shadow:0 10px 30px rgba(0,0,0,0.3); }}
        table {{ width:100%; border-collapse: collapse; margin-top:12px; }}
        th, td {{ padding:10px; text-align:left; border-bottom:1px solid #1f2937; }}
        th {{ color:#cbd5f5; font-weight:600; }}
        code {{ color:#7dd3fc; background:#0b1221; padding:2px 6px; border-radius:6px; }}
        a {{ color:#a5b4fc; }}
      </style>
    </head>
    <body>
      <div class="card">
        <h1>Gateway API</h1>
        <p>Сервис привязки устройств и приёма показаний. Документация Swagger: <a href="/docs">/docs</a>.</p>
        <table>
          <thead><tr><th>Метод</th><th>Путь</th><th>Описание</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
    </body>
    </html>
    """
    return HTMLResponse(content=content)


@app.get("/meta", include_in_schema=False)
def meta() -> Dict[str, Any]:
    return {"status": "ok", "message": "Gateway API is running", "docs": "/docs", "routes": {r["name"]: f"{r['method']} {r['path']}" for r in ROUTES}}


class CreatePairCodeRequest(BaseModel):
    telegram_id: str
    telegram_username: Optional[str] = None
    code: Optional[str] = Field(default=None, description="Optional pre-generated code to register to this user")
    friendly_name: Optional[str] = None


class CreatePairCodeResponse(BaseModel):
    pair_code: str
    expires_in_s: int = 3600


def ensure_user(db: Session, telegram_id: str, telegram_username: Optional[str]) -> None:
    user = db.get(User, telegram_id)
    if not user:
        user = User(telegram_id=telegram_id, telegram_username=telegram_username)
        db.add(user)
    else:
        if telegram_username and user.telegram_username != telegram_username:
            user.telegram_username = telegram_username


@app.post("/api/pair-codes", response_model=CreatePairCodeResponse)
def create_pair_code(body: CreatePairCodeRequest, db: Session = Depends(get_db)) -> CreatePairCodeResponse:
    ensure_user(db, body.telegram_id, body.telegram_username)
    db.flush()
    code = body.code or "".join(secrets.choice(string.ascii_uppercase + string.digits) for _ in range(6))

    existing_claim = db.get(PairCodeClaim, code)
    if existing_claim:
        if existing_claim.telegram_id == body.telegram_id:
            return CreatePairCodeResponse(pair_code=code)
        raise HTTPException(status_code=409, detail="Pair code already exists")

    existing_pc = db.get(PairCode, code)
    if existing_pc:
        if existing_pc.telegram_id == body.telegram_id:
            return CreatePairCodeResponse(pair_code=code)
        raise HTTPException(status_code=409, detail="Pair code already exists")

    pc = PairCode(
        code=code,
        telegram_id=body.telegram_id,
        created_at=int(time.time()),
        friendly_name=body.friendly_name,
    )
    db.add(pc)
    db.commit()
    return CreatePairCodeResponse(pair_code=pc.code)


class PairDeviceRequest(BaseModel):
    pair_code: str
    hw_uid: Optional[str] = None
    friendly_name: Optional[str] = None


class PairDeviceResponse(BaseModel):
    device_id: str
    device_token: str


@app.post("/api/devices/pair", response_model=PairDeviceResponse)
def pair_device(body: PairDeviceRequest, db: Session = Depends(get_db)) -> PairDeviceResponse:
    token = secrets.token_hex(16)
    claim = db.get(PairCodeClaim, body.pair_code)
    if claim:
        if claim.telegram_id is None:
            raise HTTPException(status_code=400, detail="Invalid claim state")
        device = db.get(Device, claim.device_id)
        if not device:
            device = Device(
                id=claim.device_id,
                owner_telegram_id=claim.telegram_id,
                token=token,
                pair_code=body.pair_code,
                hw_uid=body.hw_uid,
                friendly_name=body.friendly_name or claim.friendly_name,
            )
            db.add(device)
        else:
            device.token = token
            device.pair_code = body.pair_code or device.pair_code
            device.hw_uid = body.hw_uid or device.hw_uid
            device.friendly_name = body.friendly_name or claim.friendly_name or device.friendly_name
        db.commit()
        return PairDeviceResponse(device_id=device.id, device_token=token)

    pc = db.get(PairCode, body.pair_code)
    if not pc:
        raise HTTPException(status_code=404, detail="Pair code not found")

    device_id = str(uuid.uuid4())
    device = Device(
        id=device_id,
        owner_telegram_id=pc.telegram_id,
        token=token,
        pair_code=body.pair_code,
        hw_uid=body.hw_uid,
        friendly_name=body.friendly_name or pc.friendly_name,
    )
    db.add(device)
    db.add(
        PairCodeClaim(
            code=body.pair_code,
            device_id=device_id,
            telegram_id=pc.telegram_id,
            claimed_at=int(time.time()),
            friendly_name=pc.friendly_name,
        )
    )
    db.delete(pc)
    db.commit()
    return PairDeviceResponse(device_id=device_id, device_token=token)


class CreateReadingRequest(BaseModel):
    device_id: str
    value: float
    timestamp: Optional[int] = None
    image_url: Optional[str] = None


class CreateReadingResponse(BaseModel):
    reading_id: str


class ReadingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    device_id: str
    value: float
    timestamp: int
    image_url: Optional[str] = None


def device_from_token(db: Session = Depends(get_db), authorization: Optional[str] = Header(None)) -> Device:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    token = authorization.split(" ", 1)[1]
    device = db.execute(select(Device).where(Device.token == token)).scalar_one_or_none()
    if not device:
        raise HTTPException(status_code=401, detail="Invalid token")
    return device


@app.post("/api/readings", response_model=CreateReadingResponse)
def create_reading(body: CreateReadingRequest, device: Device = Depends(device_from_token), db: Session = Depends(get_db)) -> CreateReadingResponse:
    if device.id != body.device_id:
        raise HTTPException(status_code=403, detail="Token does not match device")
    reading = Reading(
        id=str(uuid.uuid4()),
        device_id=device.id,
        value=body.value,
        timestamp=body.timestamp or int(time.time()),
        image_url=body.image_url,
    )
    db.add(reading)
    db.commit()
    rds = get_redis()
    if rds:
        try:
            rds.set(
                f"last:{device.id}",
                json.dumps(
                    {
                        "id": reading.id,
                        "device_id": reading.device_id,
                        "value": reading.value,
                        "timestamp": reading.timestamp,
                        "image_url": reading.image_url,
                    }
                ),
            )
        except Exception:
            pass
    return CreateReadingResponse(reading_id=reading.id)


class ListDevicesResponse(BaseModel):
    devices: List[Dict[str, Any]]


@app.get("/api/devices", response_model=ListDevicesResponse)
def list_devices(telegram_id: str, db: Session = Depends(get_db)) -> ListDevicesResponse:
    devices = db.execute(select(Device).where(Device.owner_telegram_id == telegram_id)).scalars().all()
    return ListDevicesResponse(
        devices=[
            {
                "id": d.id,
                "owner_telegram_id": d.owner_telegram_id,
                "pair_code": d.pair_code,
                "hw_uid": d.hw_uid,
                "friendly_name": d.friendly_name,
                "capture_interval_s": d.capture_interval_s,
            }
            for d in devices
        ]
    )


class ListReadingsResponse(BaseModel):
    readings: List[ReadingOut]


@app.get("/api/readings", response_model=ListReadingsResponse)
def list_readings(device_id: str, limit: int = 10, db: Session = Depends(get_db)) -> ListReadingsResponse:
    device = db.get(Device, device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    cached = None
    rds = get_redis()
    if rds:
        try:
            data = rds.get(f"last:{device_id}")
            if data:
                cached = json.loads(data)
        except Exception:
            cached = None
    filtered = db.execute(select(Reading).where(Reading.device_id == device_id).order_by(Reading.timestamp)).scalars().all()
    readings = [ReadingOut.model_validate(r) for r in filtered[-limit:]]
    if cached:
        readings = readings[-(limit - 1):] + [ReadingOut(**cached)]
    if not readings:
        raise HTTPException(status_code=404, detail="No readings")
    return ListReadingsResponse(readings=readings)


class DeviceConfigUpdate(BaseModel):
    telegram_id: str
    capture_interval_s: Optional[int] = None


class DeviceConfig(BaseModel):
    device_id: str
    capture_interval_s: Optional[int] = None


@app.post("/api/devices/{device_id}/config", response_model=DeviceConfig)
def update_device_config(device_id: str, body: DeviceConfigUpdate, db: Session = Depends(get_db)) -> DeviceConfig:
    device = db.get(Device, device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    if device.owner_telegram_id != body.telegram_id:
        raise HTTPException(status_code=403, detail="Forbidden")
    device.capture_interval_s = body.capture_interval_s
    db.commit()
    return DeviceConfig(device_id=device_id, capture_interval_s=device.capture_interval_s)


@app.get("/api/devices/{device_id}/config", response_model=DeviceConfig)
def get_device_config(device_id: str, db: Session = Depends(get_db)) -> DeviceConfig:
    device = db.get(Device, device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    return DeviceConfig(device_id=device_id, capture_interval_s=device.capture_interval_s)


class CommandResponse(BaseModel):
    device_id: str
    capture_interval_s: Optional[int] = None
    snapshot_request: bool = False


@app.get("/api/devices/{device_id}/commands", response_model=CommandResponse)
def get_device_commands(device_id: str, device: Device = Depends(device_from_token), db: Session = Depends(get_db)) -> CommandResponse:
    if device.id != device_id:
        raise HTTPException(status_code=403, detail="Token does not match device")
    req = db.get(SnapshotRequest, device_id)
    return CommandResponse(device_id=device_id, capture_interval_s=device.capture_interval_s, snapshot_request=bool(req))


class SnapshotRequestBody(BaseModel):
    telegram_id: str


@app.post("/api/devices/{device_id}/snapshot-request")
def request_snapshot(device_id: str, body: SnapshotRequestBody, db: Session = Depends(get_db)) -> Dict[str, str]:
    device = db.get(Device, device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    if device.owner_telegram_id != body.telegram_id:
        raise HTTPException(status_code=403, detail="Forbidden")
    db.merge(SnapshotRequest(device_id=device_id, requested_at=int(time.time())))
    db.commit()
    return {"status": "queued"}


class SnapshotPayload(BaseModel):
    value: Optional[float] = None
    timestamp: Optional[int] = None
    image_b64: str


@app.post("/api/devices/{device_id}/snapshot")
def submit_snapshot(device_id: str, body: SnapshotPayload, device: Device = Depends(device_from_token), db: Session = Depends(get_db)) -> Dict[str, str]:
    if device.id != device_id:
        raise HTTPException(status_code=403, detail="Token does not match device")
    file_path = None
    try:
        file_name = f"{device_id}_{body.timestamp or int(time.time())}.jpg"
        file_path = os.path.join(SNAPSHOT_DIR, file_name)
        with open(file_path, "wb") as f:
            f.write(base64.b64decode(body.image_b64))
    except Exception:
        file_path = None
    snap = Snapshot(
        device_id=device_id,
        value=body.value,
        timestamp=body.timestamp or int(time.time()),
        image_b64=body.image_b64,
        file_path=file_path,
    )
    db.merge(snap)
    req = db.get(SnapshotRequest, device_id)
    if req:
        db.delete(req)
    db.commit()
    prod = get_producer()
    if prod:
        event = {
            "device_id": device_id,
            "value": body.value,
            "timestamp": snap.timestamp,
            "file_path": file_path,
        }
        try:
            prod.send(KAFKA_TOPIC_SNAPSHOT, event)
        except Exception:
            pass
    return {"status": "stored"}


class SnapshotOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    device_id: str
    value: Optional[float] = None
    timestamp: int
    image_b64: str


@app.get("/api/devices/{device_id}/snapshot", response_model=SnapshotOut)
def get_snapshot(device_id: str, telegram_id: str, db: Session = Depends(get_db)) -> SnapshotOut:
    device = db.get(Device, device_id)
    if not device:
        raise HTTPException(status_code=404, detail="Device not found")
    if device.owner_telegram_id != telegram_id:
        raise HTTPException(status_code=403, detail="Forbidden")
    snap = db.get(Snapshot, device_id)
    if not snap:
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return SnapshotOut.model_validate(snap)


class PairCodeStatus(BaseModel):
    code: str
    status: str
    owner_telegram_id: str
    device_id: Optional[str] = None
    claimed_at: Optional[int] = None
    friendly_name: Optional[str] = None


@app.get("/api/pair-codes/{code}", response_model=PairCodeStatus)
def pair_code_status(code: str, db: Session = Depends(get_db)) -> PairCodeStatus:
    pc = db.get(PairCode, code)
    if pc:
        return PairCodeStatus(code=pc.code, status="pending", owner_telegram_id=pc.telegram_id, friendly_name=pc.friendly_name)
    claim = db.get(PairCodeClaim, code)
    if claim:
        return PairCodeStatus(
            code=claim.code,
            status="paired",
            owner_telegram_id=claim.telegram_id,
            device_id=claim.device_id,
            claimed_at=claim.claimed_at,
            friendly_name=claim.friendly_name,
        )
    raise HTTPException(status_code=404, detail="Pair code not found")
