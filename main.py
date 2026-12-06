import json
import os
from openai import OpenAI
import tools

key = ""

def main():
    client = OpenAI()
    client.api_key = key
    tools_list = tools.load_tools("tools")
    instructions = (
        "Jesteś Jarvis, stworzony i używany przez pana Filipa. "
        "Odpowiadaj po polsku. Jeśli użytkownik wyraźnie kończy rozmowę, "
        "wywołaj narzędzie end_conversation."
    )
    previous_response_id = None

    end_requested = False

    while True:
        if end_requested:
            break
        msg = input("Wpisz pytanie (lub 'koniec', aby zakończyć): ").strip()
        if msg.lower() in {"koniec", "exit", "quit"}:
            break
        if not msg:
            continue

        request = {
            "model": "gpt-4o-mini",
            "input": msg,
            "instructions": instructions,
            "tools": tools_list,
        }
        if previous_response_id:
            request["previous_response_id"] = previous_response_id
        response = client.responses.create(**request)

        while True:
            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                break

            outputs = []
            for item in calls:
                try:
                    result = tools.TOOLS[item.name](**json.loads(item.arguments))
                    if item.name == "end_conversation":
                        end_requested = True
                except Exception as error:
                    result = f"Narzędzie {item.name} nie powiodło się: {error}"
                outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": item.call_id,
                        "output": str(result),
                    }
                )

            response = client.responses.create(
                model="gpt-4o-mini",
                previous_response_id=response.id,
                input=outputs,
                instructions=instructions,
                tools=tools_list,
            )

        if response.output_text:
            print(response.output_text)
            tools.speak(response.output_text, key)
        previous_response_id = None if end_requested else response.id


if __name__ == "__main__":
    main()