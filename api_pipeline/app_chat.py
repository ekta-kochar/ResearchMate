"""Launch the conversational ResearchMate interface with its own chat history."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    run_path(
        str(Path(__file__).with_name("app.py")),
        init_globals={"CONVERSATIONAL": True},
    )
