from pathlib import Path
import wakeonlan

MEMORY_DIR = Path(__file__).resolve().parent / "memory"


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

TOOLS = {
    "add_to_memory": add_to_memory,
    "list_memory_files": list_memory_files,
    "read_memory": read_memory,
    "wake_on_lan": wake_on_lan
}