import json
import os
from pathlib import Path
from openai import OpenAI
import tools
from tools import TOOLS

def load_tools(folder_path: str) -> list:
    tools_list = []
    tool_folder = Path(__file__).resolve().parent / folder_path
    for file_path in tool_folder.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            tools_list.append(json.load(f))
    return tools_list

def main():
    client = OpenAI(api_key="")
    tools_list = load_tools("tools")
    instructions = "Jesteś Jarvis, stworzony i używany przez pana Filipa"
    previous_response_id = None

    while True:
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
                    result = TOOLS[item.name](**json.loads(item.arguments))
                except Exception as error:
                    result = f"Narzędzie {item.name} nie powiodło się: {error}"
                outputs.append({
                    "type": "function_call_output",
                    "call_id": item.call_id,
                    "output": str(result),
                })

            response = client.responses.create(
                model="gpt-4o",
                previous_response_id=response.id,
                input=outputs,
                instructions=instructions,
                tools=tools_list,
            )

        tools.speak(response.output_text)
        previous_response_id = response.id


if __name__ == "__main__":
    main()