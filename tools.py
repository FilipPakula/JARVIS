import asyncio
import io
import json
import os
from pathlib import Path

import sounddevice as sd
import soundfile as sf
import wakeonlan
from openai import OpenAI
from tapo import ApiClient

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
tapo_ip = "192.168.68.57"
EMAIL = "dampakdp"
PASSWORD = ""

def load_tools(folder_path: str) -> list:
    tools_list = []
    tool_folder = Path(__file__).resolve().parent / folder_path
    for file_path in tool_folder.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            tools_list.append(json.load(f))
    return tools_list

def _memory_file(name):
    if not isinstance(name, str) or not name.strip() or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Nazwa pliku jest nieprawidłowa.")

    memory_dir = MEMORY_DIR.resolve()
    path = (memory_dir / name).resolve()
    if path.parent != memory_dir:
        raise ValueError("Plik musi znajdować się bezpośrednio w folderze pamięci.")
    return path


def add_to_memory(name, text):
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _memory_file(name)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n")


def list_memory_files():
    if not MEMORY_DIR.exists():
        return "Pamięć jest pusta."

    files = []
    for path in sorted(MEMORY_DIR.iterdir(), key=lambda item: item.name.lower()):
        try:
            memory_path = _memory_file(path.name)
        except ValueError:
            continue
        if memory_path.is_file():
            files.append(path.name)

    if not files:
        return "Pamięć jest pusta."
    return "Dostępne pliki pamięci:\n" + "\n".join(f"- {name}" for name in files)


def read_memory(name):
    try:
        path = _memory_file(name)
    except ValueError as error:
        return str(error)

    if not path.is_file():
        return f"Nie znaleziono pliku pamięci: {name}"
    return path.read_text(encoding="utf-8")

def wake_on_lan():
    wakeonlan.wake("30:56:0F:05:C7:73")

async def light_on():
    client = ApiClient(EMAIL, PASSWORD)
    bulb = await client.l530(tapo_ip)

    await bulb.on()
    await asyncio.sleep(1)
    await bulb.set_brightness(50)

async def light_off():
    client = ApiClient(EMAIL, PASSWORD)
    bulb = await client.l530(tapo_ip)

    await bulb.off()

async def disco(seconds):
    client = ApiClient(EMAIL, PASSWORD)
    bulb = await client.l530(tapo_ip)
    await bulb.on()

    kolory = [0, 120, 240, 60, 300]
    loops = int(seconds / 5)

    for _ in range(loops):
        for hue in kolory:
            await bulb.set_hue_saturation(hue, 100)
            await asyncio.sleep(1)

    await bulb.set_color_temperature(3000)

async def brightness(value):
    client = ApiClient(EMAIL, PASSWORD)
    bulb = await client.l530(tapo_ip)

    await bulb.set_brightness(value)

def async_on():
    asyncio.run(light_on())

def async_off():
    asyncio.run(light_off())

def async_disco(time):
    asyncio.run(disco(time))

def async_brightness(value):
    asyncio.run(brightness(value))


def speak(text: str, key):
    client = OpenAI()
    client.api_key = key
    response = client.audio.speech.create(
        model="tts-1",
        voice="onyx",
        input=text,
    )
    audio_stream = io.BytesIO(response.content)
    data, sample_rate = sf.read(audio_stream)
    sd.play(data, sample_rate)
    sd.wait()


def end_conversation():
    return "Kończę bieżącą rozmowę. Następne pytanie rozpocznie nową."

TOOLS = {
    "add_to_memory": add_to_memory,
    "list_memory_files": list_memory_files,
    "read_memory": read_memory,
    "wake_on_lan": wake_on_lan,
    "light_on": async_on,
    "light_off": async_off,
    "disco": async_disco,
    "brightness": async_brightness,
    "end_conversation": end_conversation,
}