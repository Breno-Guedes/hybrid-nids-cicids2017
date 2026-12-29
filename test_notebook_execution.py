"""Valida a estrutura e a sintaxe do notebook sem executar o treinamento."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "NIDS_CICIDS2017_SBRC_2027.ipynb"
PROJECT_FILES = (
    Path("data_pipeline/loader.py"),
    Path("models/architectures.py"),
    Path("models/train_local.py"),
    Path("dataset/CIC-IDS2017"),
)


def main():
    missing = [str(path) for path in PROJECT_FILES if not (ROOT / path).exists()]
    if missing:
        raise FileNotFoundError("Required project files are missing: " + ", ".join(missing))

    with NOTEBOOK.open(encoding="utf-8") as file:
        notebook = json.load(file)

    if notebook.get("nbformat", 0) < 4:
        raise ValueError("Unsupported notebook format (nbformat < 4).")

    code_cells = 0
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        code_cells += 1
        source = "".join(cell.get("source", []))
        python_lines = [
            line for line in source.splitlines()
            if not line.lstrip().startswith(("%", "!"))
        ]
        try:
            compile("\n".join(python_lines), f"{NOTEBOOK.name}:cell-{index}", "exec")
        except SyntaxError as error:
            raise SyntaxError(f"Syntax error in cell {index}: {error}") from error

    print(f"OK: {NOTEBOOK.name}: {code_cells} code cells compiled; experiment was not executed.")


if __name__ == "__main__":
    main()
