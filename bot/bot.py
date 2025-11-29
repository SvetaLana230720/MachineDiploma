import asyncio
import os
import base64
from pathlib import Path
from typing import Optional

import httpx
from aiogram import Bot, Dispatcher, types
from aiogram.client.default import DefaultBotProperties
from aiogram.filters import Command
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup
import datetime


GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://localhost:8000")
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")

if not BOT_TOKEN:
    raise RuntimeError("Set TELEGRAM_BOT_TOKEN env var")

bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode="HTML"))
dp = Dispatcher()

known_users: set[str] = set()
last_snapshots: dict[str, int] = {}  # device_id -> timestamp
last_snapshot_values: dict[str, float] = {}  # device_id -> value

async def gateway_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10)


async def snapshot_watcher() -> None:
    while True:
        if not known_users:
            await asyncio.sleep(10)
            continue
        async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
            for user in list(known_users):
                try:
                    devices_resp = await client.get("/api/devices", params={"telegram_id": user})
                    if devices_resp.status_code != 200:
                        continue
                    devices = devices_resp.json().get("devices", [])
                    for d in devices:
                        device_id = d["id"]
                        snap_resp = await client.get(f"/api/devices/{device_id}/snapshot", params={"telegram_id": user})
                        if snap_resp.status_code != 200:
                            continue
                        snap = snap_resp.json()
                        ts = snap.get("timestamp") or 0
                        if last_snapshots.get(device_id, 0) >= ts:
                            continue
                        last_snapshots[device_id] = ts
                        prev_val = last_snapshot_values.get(device_id)
                        cur_val = snap.get("value")
                        if cur_val is not None:
                            try:
                                cur_val_f = float(cur_val)
                            except Exception:
                                cur_val_f = None
                        else:
                            cur_val_f = None
                        delta = None
                        if prev_val is not None and cur_val_f is not None:
                            delta = cur_val_f - prev_val
                        if cur_val_f is not None:
                            last_snapshot_values[device_id] = cur_val_f
                        img_bytes = base64.b64decode(snap["image_b64"])
                        caption = (
                            f"Устройство: {d.get('friendly_name') or d.get('pair_code') or device_id}\n"
                            f"Показание: {snap.get('value')}"
                        )
                        if delta is not None:
                            caption += f"\nΔ от прошлого: {delta:+.3f}"
                        caption += f"\nВремя: {fmt_ts(ts)}"
                        await bot.send_photo(user, types.BufferedInputFile(img_bytes, filename="snapshot.jpg"), caption=caption)
                except Exception:
                    continue
        await asyncio.sleep(15)


async def resolve_device_id(device_id_or_code: str) -> Optional[str]:
    if len(device_id_or_code) == 36:
        return device_id_or_code
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        status_resp = await client.get(f"/api/pair-codes/{device_id_or_code}")
    if status_resp.status_code == 200:
        data = status_resp.json()
        return data.get("device_id")
    return None


def fmt_ts(ts: Optional[int]) -> str:
    if not ts:
        return "-"
    try:
        return datetime.datetime.fromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


@dp.message(Command("start"))
async def cmd_start(message: types.Message) -> None:
    await cmd_help(message)
    known_users.add(str(message.from_user.id))


@dp.message(Command("add_device"))
async def cmd_add_device(message: types.Message) -> None:
    telegram_id = str(message.from_user.id)
    username: Optional[str] = message.from_user.username
    parts = message.text.split(maxsplit=2)
    if len(parts) < 2 or not parts[1].strip():
        await message.answer("ℹ️ Укажи код устройства: <code>/add_device YOUR_CODE [friendly_name]</code>\nДля теста можешь написать: <code>/add_device DEVTEST</code>")
        return
    provided_code = parts[1].strip()
    friendly_name = parts[2].strip() if len(parts) == 3 else None
    payload = {"telegram_id": telegram_id, "telegram_username": username, "code": provided_code, "friendly_name": friendly_name}
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        resp = await client.post("/api/pair-codes", json=payload)
    if resp.status_code == 409:
        # Try to show status for clarity.
        async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
            status_resp = await client.get(f"/api/pair-codes/{provided_code}")
        if status_resp.status_code == 200:
            data = status_resp.json()
            if data.get("owner_telegram_id") == telegram_id:
                if data.get("status") == "paired":
                    await message.answer(
                        f"ℹ️ Код <b>{provided_code}</b> уже привязан к тебе. device_id: <code>{data.get('device_id')}</code>\n"
                        f"Статус: paired. Попробуй /my_devices или /code_status {provided_code}."
                    )
                else:
                    await message.answer(
                        f"ℹ️ Код <b>{provided_code}</b> уже зарегистрирован на тебя и ждёт подключения устройства.\n"
                        f"Статус: pending. Включи Raspberry Pi."
                    )
                return
            await message.answer(f"⚠️ Код <b>{provided_code}</b> уже занят другим пользователем.")
            return
        await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    if resp.status_code != 200:
        await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    pair_code = resp.json()["pair_code"]
    await message.answer(
        f"✅ Код <b>{pair_code}</b> закреплён за твоим аккаунтом.\n"
        f"Включи Raspberry Pi в сеть — устройство появится в /my_devices после первого подключения.\n"
        f"Статус кода: /code_status {pair_code}"
    )
    known_users.add(telegram_id)


@dp.message(Command("my_devices"))
async def cmd_my_devices(message: types.Message) -> None:
    telegram_id = str(message.from_user.id)
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        resp = await client.get("/api/devices", params={"telegram_id": telegram_id})
    if resp.status_code != 200:
        await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    devices = resp.json().get("devices", [])
    if not devices:
        await message.answer("Устройства не найдены. Отправь /add_device с кодом из коробки.")
        return
    for d in devices:
        name = d.get("friendly_name") or "без имени"
        code = d.get("pair_code") or "—"
        device_id = d["id"]
        kb = InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(text="📸 Snapshot", callback_data=f"snap:{device_id}"),
                    InlineKeyboardButton(text="ℹ️ Last", callback_data=f"last:{device_id}"),
                ],
                [
                    InlineKeyboardButton(text="⏱ 1 мин", callback_data=f"interval:{device_id}:60"),
                    InlineKeyboardButton(text="⏱ 5 мин", callback_data=f"interval:{device_id}:300"),
                ],
            ]
        )
        await message.answer(f"<b>{name}</b> (code: <code>{code}</code>)\nID: <code>{device_id}</code>", reply_markup=kb)
    known_users.add(telegram_id)


@dp.message(Command("last"))
async def cmd_last(message: types.Message) -> None:
    parts = message.text.split(maxsplit=1)
    if len(parts) != 2:
        await message.answer("Использование: /last <device_id>")
        return
    device_id = await resolve_device_id(parts[1].strip())
    if not device_id:
        await message.answer("❌ Устройство не найдено. Проверь ID или код.")
        return
    params = {"device_id": device_id, "limit": 1}
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        resp = await client.get("/api/readings", params=params)
    if resp.status_code != 200:
        if resp.status_code == 404:
            await message.answer("Нет показаний.")
        else:
            await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    readings = resp.json().get("readings", [])
    if not readings:
        await message.answer("Нет показаний.")
        return
    r = readings[-1]
    text = f"Последнее: значение={r['value']} время={fmt_ts(r['timestamp'])}"
    if r.get("image_url"):
        text += f"\nimage: {r['image_url']}"
    await message.answer(text)


@dp.callback_query(lambda c: c.data and c.data.startswith("snap:"))
async def cb_snapshot(call: types.CallbackQuery) -> None:
    _, device_id = call.data.split(":", 1)
    message_like = types.Message(
        message_id=call.message.message_id,
        date=call.message.date,
        chat=call.message.chat,
        from_user=call.from_user,
        sender_chat=call.message.sender_chat,
        text=f"/snapshot {device_id}",
    )
    await cmd_snapshot(message_like)
    await call.answer()


@dp.callback_query(lambda c: c.data and c.data.startswith("last:"))
async def cb_last(call: types.CallbackQuery) -> None:
    _, device_id = call.data.split(":", 1)
    message_like = types.Message(
        message_id=call.message.message_id,
        date=call.message.date,
        chat=call.message.chat,
        from_user=call.from_user,
        sender_chat=call.message.sender_chat,
        text=f"/last {device_id}",
    )
    await cmd_last(message_like)
    await call.answer()


@dp.callback_query(lambda c: c.data and c.data.startswith("interval:"))
async def cb_interval(call: types.CallbackQuery) -> None:
    _, device_id, interval = call.data.split(":", 2)
    message_like = types.Message(
        message_id=call.message.message_id,
        date=call.message.date,
        chat=call.message.chat,
        from_user=call.from_user,
        sender_chat=call.message.sender_chat,
        text=f"/set_interval {device_id} {interval}",
    )
    await cmd_set_interval(message_like)
    await call.answer(f"Интервал отправлен: {interval} сек")


@dp.message(Command("code_status"))
async def cmd_code_status(message: types.Message) -> None:
    parts = message.text.split(maxsplit=1)
    if len(parts) != 2 or not parts[1].strip():
        await message.answer("ℹ️ Использование: <code>/code_status YOUR_CODE</code>")
        return
    code = parts[1].strip()
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        resp = await client.get(f"/api/pair-codes/{code}")
    if resp.status_code == 404:
        await message.answer(f"❓ Код <b>{code}</b> не найден.")
        return
    if resp.status_code != 200:
        await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    data = resp.json()
    status = data.get("status")
    device_id = data.get("device_id")
    fname = data.get("friendly_name") or "без имени"
    if status == "pending":
        await message.answer(f"⌛ Код <b>{code}</b> зарегистрирован (имя: {fname}), жду подключения устройства.")
    elif status == "paired":
        await message.answer(f"✅ Код <b>{code}</b> привязан. device_id: <code>{device_id}</code> (имя: {fname})")
    else:
        await message.answer(f"Статус кода {code}: {status}")


@dp.message(Command("help"))
async def cmd_help(message: types.Message) -> None:
    text = (
        "👋 Бизнес-логика бота:\n"
        "1) Привязка: <code>/add_device YOUR_CODE</code> (из коробки или <code>DEVTEST</code> для теста).\n"
        "2) Код привязан — устройство появится в /my_devices после первого подключения агента.\n"
        "3) Статус кода: <code>/code_status CODE</code> (pending/paired + device_id).\n"
        "4) Фото по запросу: <code>/snapshot DEVICE_ID</code> или код — бот запрашивает кадр у агента и присылает его.\n"
        "5) Автофото: <code>/set_interval DEVICE_ID SECONDS</code> — задаёт частоту снимков (агент подтянет настройку).\n"
        "6) Показания: <code>/last DEVICE_ID</code> — последнее значение.\n"
        "7) Список устройств: <code>/my_devices</code> (кнопки Snapshot/Last/Интервал).\n"
        "8) Тестовое фото: <code>/test_image</code> — пришлёт демо-снимок с показанием.\n\n"
        "Совет: если агент перезапускали, заново привяжите код через /add_device и запустите агента с тем же кодом."
    )
    await message.answer(text)


@dp.message(Command("snapshot"))
async def cmd_snapshot(message: types.Message) -> None:
    parts = message.text.split(maxsplit=1)
    if len(parts) != 2 or not parts[1].strip():
        await message.answer("ℹ️ Использование: <code>/snapshot DEVICE_ID</code>")
        return
    device_id_or_code = parts[1].strip()
    device_id = await resolve_device_id(device_id_or_code)
    if not device_id:
        await message.answer("❌ Устройство не найдено. Проверь ID или код.")
        return
    telegram_id = str(message.from_user.id)
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        req = await client.post(f"/api/devices/{device_id}/snapshot-request", json={"telegram_id": telegram_id})
        if req.status_code != 200:
            await message.answer(f"❌ Ошибка: {req.status_code} {req.text}")
            return
        await message.answer("⌛ Запрашиваю фото, подожди...")
        snapshot = None
        for _ in range(15):
            resp = await client.get(f"/api/devices/{device_id}/snapshot", params={"telegram_id": telegram_id})
            if resp.status_code == 200:
                snapshot = resp.json()
                break
            await asyncio.sleep(1)
    if not snapshot:
        await message.answer("⏳ Фото не успело прийти, попробуй позже.")
        return
    img_bytes = base64.b64decode(snapshot["image_b64"])
    prev_val = last_snapshot_values.get(device_id)
    cur_val = snapshot.get("value")
    delta_txt = ""
    if cur_val is not None:
        try:
            cur_val_f = float(cur_val)
            if prev_val is not None:
                delta_txt = f"\nΔ от прошлого: {cur_val_f - prev_val:+.3f}"
            last_snapshot_values[device_id] = cur_val_f
        except Exception:
            cur_val_f = cur_val
    caption = f"Показание: {cur_val}{delta_txt}\nВремя: {fmt_ts(snapshot.get('timestamp'))}"
    await message.answer_photo(types.BufferedInputFile(img_bytes, filename="snapshot.jpg"), caption=caption)


@dp.message(Command("test_image"))
async def cmd_test_image(message: types.Message) -> None:
    candidates = [
        Path(__file__).resolve().parents[1] / "tests" / "images" / "image.png",
        Path("/app/assets/test_image.png"),
        Path("/app/assets/test_image.jpg"),
        Path("/app/assets/image.png"),
    ]
    img_path = next((p for p in candidates if p.exists()), None)
    if not img_path:
        await message.answer("❌ Тестовое изображение не найдено.")
        return
    demo_reading = "115342"
    prev = last_snapshot_values.get("demo")
    delta_txt = ""
    try:
        demo_val = float(demo_reading)
        if prev is not None:
            delta_txt = f"\nΔ от прошлого: {demo_val - prev:+.3f}"
        last_snapshot_values["demo"] = demo_val
    except Exception:
        pass
    caption = f"Тестовое фото\nПоказание (пример): {demo_reading}{delta_txt}"
    with img_path.open("rb") as f:
        data = f.read()
    await message.answer_photo(types.BufferedInputFile(data, filename="test_image.jpg"), caption=caption)


@dp.message(Command("set_interval"))
async def cmd_set_interval(message: types.Message) -> None:
    parts = message.text.split(maxsplit=2)
    if len(parts) != 3:
        await message.answer("ℹ️ Использование: <code>/set_interval DEVICE_ID SECONDS</code>")
        return
    device_id_or_code, interval = parts[1].strip(), parts[2].strip()
    if not interval.isdigit():
        await message.answer("⛔ Интервал должен быть числом (секунды).")
        return
    device_id = await resolve_device_id(device_id_or_code)
    if not device_id:
        await message.answer("❌ Устройство не найдено. Проверь ID или код.")
        return
    capture_interval_s = int(interval)
    telegram_id = str(message.from_user.id)
    async with httpx.AsyncClient(base_url=GATEWAY_URL, timeout=10) as client:
        resp = await client.post(
            f"/api/devices/{device_id}/config",
            json={"telegram_id": telegram_id, "capture_interval_s": capture_interval_s},
        )
    if resp.status_code != 200:
        await message.answer(f"❌ Ошибка: {resp.status_code} {resp.text}")
        return
    await message.answer(f"✅ Интервал автофото для {device_id} установлен: {capture_interval_s} сек.")


async def main() -> None:
    asyncio.create_task(snapshot_watcher())
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
