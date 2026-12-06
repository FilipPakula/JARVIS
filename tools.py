import asyncio
import io
import json
import os
from pathlib import Path
import time
import wave

import numpy as np
import sounddevice as sd
import soundfile as sf
from openai import OpenAI
import wakeonlan
from tapo import ApiClient

SAMPLE_RATE = 16000
CHANNELS = 1
MODEL = "gpt-4o-mini"
WAKE_WORD = "Hey Jarvis"
WAKE_THRESHOLD = float(os.getenv("JARVIS_WAKE_THRESHOLD", "0.35"))
BLOCK_SIZE = 1280
SILENCE_THRESHOLD = 500
END_OF_SPEECH_SILENCE_SECONDS = 1.0
INITIAL_SILENCE_TIMEOUT_SECONDS = 8.0
MAX_RECORDING_SECONDS = 30.0

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
tapo_ip = "192.168.68.57"
EMAIL = os.getenv("TAPO_EMAIL", "")
PASSWORD = os.getenv("TAPO_PASSWORD", "")


def _input_device():
    device = os.getenv("JARVIS_INPUT_DEVICE", "").strip()
    if not device:
        return None
    try:
        return int(device)
    except ValueError:
        return device


def speak(text: str):
    client = OpenAI()
    response = client.audio.speech.create(
        model="tts-1",
        voice="onyx",
        input=text
    )

    audio_stream = io.BytesIO(response.content)
    data, fs = sf.read(audio_stream)

    sd.play(data, fs)
    sd.wait()


def record_audio() -> bytes | None:
    audio_chunks = []
    silence_frames = 0
    initial_silence_frames = 0
    speaking = False
    max_silence_frames = int(END_OF_SPEECH_SILENCE_SECONDS * SAMPLE_RATE / BLOCK_SIZE)
    max_initial_silence_frames = int(INITIAL_SILENCE_TIMEOUT_SECONDS * SAMPLE_RATE / BLOCK_SIZE)
    max_recording_frames = int(MAX_RECORDING_SECONDS * SAMPLE_RATE / BLOCK_SIZE)

    with sd.InputStream(
        device=_input_device(),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=BLOCK_SIZE,
    ) as stream:
        for _ in range(max_recording_frames):
            audio, _ = stream.read(BLOCK_SIZE)
            samples = np.asarray(audio).reshape(-1).astype(np.int16)
            level = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))

            if not speaking:
                if level < SILENCE_THRESHOLD:
                    initial_silence_frames += 1
                    if initial_silence_frames >= max_initial_silence_frames:
                        break
                    continue
                speaking = True

            audio_chunks.append(samples.tobytes())
            if level >= SILENCE_THRESHOLD:
                silence_frames = 0
            else:
                silence_frames += 1
                if silence_frames >= max_silence_frames:
                    break

    if not audio_chunks:
        return None

    audio_file = io.BytesIO()
    with wave.open(audio_file, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(b"".join(audio_chunks))
    return audio_file.getvalue()


def load_wake_word_model():
    try:
        from openwakeword.model import Model
        from openwakeword.utils import download_models
    except ImportError as error:
        raise RuntimeError(
            "Brakuje openwakeword. Zainstaluj zależności poleceniem: "
            "python -m pip install -r requirements.txt"
        ) from error

    download_models(model_names=["hey_jarvis"])
    return Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")


def wait_for_wake_word(model) -> None:
    device = _input_device()
    print(f"Mikrofon wejściowy: {device if device is not None else 'domyślny'}")
    next_status_time = time.monotonic() + 1.0
    with sd.InputStream(
        device=device,
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
        blocksize=BLOCK_SIZE,
    ) as stream:
        while True:
            audio, _ = stream.read(BLOCK_SIZE)
            samples = np.asarray(audio).reshape(-1)
            scores = model.predict(samples)
            score = max(scores.values(), default=0.0)
            now = time.monotonic()
            if now >= next_status_time:
                level = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                print(f"Sygnał mikrofonu: {level:.0f}/32768; wynik wake word: {score:.2f} (próg {WAKE_THRESHOLD:.2f})")
                next_status_time = now + 1.0
            if score >= WAKE_THRESHOLD:
                return


def transcribe_speech(client: OpenAI) -> str:
    audio_data = record_audio()
    if not audio_data:
        return ""

    transcription = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=("speech.wav", audio_data, "audio/wav"),
        language="pl",
    )
    return transcription.text.strip()


def load_tools(folder_path: str) -> list:
    tools_list = []
    tool_folder = Path(__file__).resolve().parent / folder_path
    for file_path in tool_folder.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            tools_list.append(json.load(f))
    return tools_list


def run_conversation(client: OpenAI, tools_list: list, instructions: str, first_message: str) -> None:
    previous_response_id = None
    msg = first_message

    while True:
        request = {
            "model": MODEL,
            "input": msg,
            "instructions": instructions,
            "tools": tools_list,
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id
        response = client.responses.create(**request)
        end_conversation_requested = False

        while True:
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                break

            outputs = []
            for item in calls:
                if item.name == "end_conversation":
                    end_conversation_requested = True
                try:
                    result = TOOLS[item.name](**json.loads(item.arguments))
                except Exception as error:
                    result = f"Narzędzie {item.name} nie powiodło się: {error}"
                outputs.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": str(result),
                })

            response = client.responses.create(
                model=MODEL,
                previous_response_id=response.id,
                input=outputs,
                instructions=instructions,
                tools=tools_list,
            )

        previous_response_id = response.id
        print(response.output_text)
        try:
            speak(response.output_text)
        except Exception as error:
            print(f"Nie udało się odczytać odpowiedzi na głos: {error}")

        if end_conversation_requested:
            return

        msg = transcribe_speech(client)
        if not msg:
            print("Nie rozpoznano mowy.")
            continue
        print(f"Rozpoznano: {msg}")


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

def end_conversation():
    return "Rozmowa zakończona. Wracam do nasłuchu wake word."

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