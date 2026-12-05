import json
from pathlib import Path
from openai import OpenAI
from tools import TOOLS


def load_tools(folder_path: str) -> list:
    tools_list = []
    tool_folder = Path(__file__).resolve().parent / folder_path
    for file_path in tool_folder.glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            tools_list.append(json.load(f))
    return tools_list


def main():
    client = OpenAI(api_key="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")
    tools_list = load_tools("tools")
    instructions = "Jesteś J.A.R.V.I.S., stworzony i używany przez pana Filipa"
    previous_response_id = None

    while True:
        msg = input("Wpisz pytanie (lub 'koniec', aby zakończyć): ").strip()
        if msg.lower() in {"koniec", "exit", "quit"}:
            break
        if not msg:
            continue

        request = {
            "model": "gpt-4o",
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

        print(response.output_text)
        previous_response_id = response.id


if __name__ == "__main__":
    main()