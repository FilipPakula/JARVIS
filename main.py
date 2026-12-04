import json
from pathlib import Path
from openai import OpenAI
from tools import TOOLS

client = OpenAI()
client.api_key = ""

def load_tools(folder_path: str) -> list:
    tools_list = []
    for file_path in Path(folder_path).glob("*.json"):
        with open(file_path, "r", encoding="utf-8") as f:
            tools_list.append(json.load(f))
    return tools_list

tools_list = load_tools("tools")

msg = input()

response = client.responses.create(
    model="gpt-4o",
    input=msg,
    tools=tools_list
)

for item in response.output:
    if item.type == "function_call":
        args = json.loads(item.arguments)
        result = TOOLS[item.name](**args)