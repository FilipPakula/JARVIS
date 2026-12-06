import time
from openai import OpenAI
import tools

def main():
    client = OpenAI(api_key="")
    tools_list = tools.load_tools("tools")
    instructions = (
        "Jesteś Jarvis, stworzony i używany przez pana Filipa. "
        "Prowadź naturalną rozmowę po polsku. Gdy rozmówca wyraźnie kończy rozmowę "
        "lub prosi, żebyś wrócił do nasłuchu, wywołaj narzędzie end_conversation. "
        "Nie kończ rozmowy po zwykłej odpowiedzi."
    )
    wake_word_model = tools.load_wake_word_model()

    while True:
        try:
            print(f"Nasłuchuję frazy aktywującej: {tools.WAKE_WORD}.")
            tools.wait_for_wake_word(wake_word_model)
            print("Wykryto wake word. Mów, słucham.")
            try:
                tools.speak("Wiatj, jak mogę pomóc?")
            except Exception as error:
                print(f"Nie udało się odtworzyć sygnału: {error}")

            msg = tools.transcribe_speech(client)
            if not msg:
                print("Nie rozpoznano mowy. Wracam do nasłuchu.")
                continue
            print(f"Rozpoznano: {msg}")
            tools.run_conversation(client, tools_list, instructions, msg)
        except KeyboardInterrupt:
            print("\nZamykanie Jarvisa.")
            break
        except Exception as error:
            print(f"Błąd nasłuchu lub rozmowy: {error}")
            time.sleep(1)


if __name__ == "__main__":
    main()