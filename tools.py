from pathlib import Path

def add_to_memory(name, text):
    dir = Path(__file__).resolve().parent / "memory"
    path = dir / name
    with open(path, "a", encoding="utf-8") as f:
        f.write(text.strip() + "\n")

TOOLS = {
    "add_to_memory": add_to_memory,
}