"""One-time automated environment setup for ResearchMate."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
ENV_PATH = BASE_DIR / ".env"
DEFAULT_MODEL = "openai/gpt-oss-20b"

STARTER_SEED_QUERIES: dict[str, str] = {
    "Biomedical AI": "medical imaging deep learning diagnosis",
    "NLP/LLM": "large language model scientific text summarization",
    "Cybersecurity": "phishing url detection machine learning",
}


def venv_python(venv_dir: Path = VENV_DIR) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def mask_secret(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def read_existing_env(env_path: Path = ENV_PATH) -> dict[str, str]:
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, val = stripped.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def write_env_file(
    api_key: str | None,
    model: str = DEFAULT_MODEL,
    env_path: Path = ENV_PATH,
) -> None:
    existing = read_existing_env(env_path)
    final_key = (api_key if api_key is not None else existing.get("GROQ_API_KEY", "")).strip()
    final_model = (model or existing.get("GROQ_MODEL") or DEFAULT_MODEL).strip()

    lines = [
        f"GROQ_API_KEY={final_key}",
        f"GROQ_MODEL={final_model}",
    ]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_supported_python() -> None:
    if sys.version_info < (3, 10):
        raise SystemExit(
            f"Python 3.10–3.14 is required, found {sys.version.split()[0]}."
        )
    if os.name == "nt" and sys.version_info >= (3, 15):
        raise SystemExit(
            f"Found Python {sys.version.split()[0]} on Windows. ChromaDB requires "
            "Python 3.14 or earlier because onnxruntime does not yet ship a Windows 3.15 wheel.\n"
            "Run with Python 3.14 (for example: py -3.14 setup_env.py)."
        )


def ensure_venv(venv_dir: Path = VENV_DIR) -> Path:
    py_exe = venv_python(venv_dir)
    if not py_exe.exists():
        print(f"Creating virtual environment in {venv_dir}...")
        venv.EnvBuilder(with_pip=True).create(venv_dir)
    else:
        print(f"Using existing virtual environment in {venv_dir}.")
    return py_exe


def install_requirements(py_exe: Path) -> None:
    req_file = BASE_DIR / "requirements-app.txt"
    print(f"Installing dependencies from {req_file.name}...")
    subprocess.run(
        [str(py_exe), "-m", "pip", "install", "-r", str(req_file)],
        cwd=str(BASE_DIR),
        check=True,
    )


def configure_env_interactive(
    provided_key: str | None,
    provided_model: str | None,
    non_interactive: bool,
    env_path: Path = ENV_PATH,
) -> None:
    existing = read_existing_env(env_path)
    existing_key = existing.get("GROQ_API_KEY", "")
    model = provided_model or existing.get("GROQ_MODEL") or DEFAULT_MODEL

    if provided_key is not None:
        write_env_file(provided_key, model=model, env_path=env_path)
        print(f"Saved GROQ_API_KEY ({mask_secret(provided_key)}) to {env_path.name}.")
        return

    if non_interactive:
        if not env_path.exists():
            write_env_file("", model=model, env_path=env_path)
            print(f"Created {env_path.name} (GROQ_API_KEY left blank in non-interactive mode).")
        return

    if existing_key and existing_key != "your_groq_api_key_here":
        answer = input(
            f"Found existing GROQ_API_KEY ({mask_secret(existing_key)}) in .env. "
            "Keep it? [Y/n]: "
        ).strip().casefold()
        if answer in ("", "y", "yes"):
            write_env_file(existing_key, model=model, env_path=env_path)
            return

    entered_key = input("Paste your GROQ_API_KEY (or press Enter to skip for now): ").strip()
    write_env_file(entered_key, model=model, env_path=env_path)
    if entered_key:
        print(f"Saved GROQ_API_KEY ({mask_secret(entered_key)}) to {env_path.name}.")
    else:
        print(f"Created {env_path.name} without a key. Add GROQ_API_KEY before using chat synthesis.")


def initialize_databases(py_exe: Path, seed_domains: bool) -> None:
    print("Initializing local ChromaDB collections, chunk indexes, and SQLite chat store...")
    init_code = (
        "from researchmate import ChatStore, ChromaPaperStore, ChromaChunkIndex, "
        "get_domain_collections, get_domain_chunk_collections\n"
        "chunk_cols = get_domain_chunk_collections()\n"
        "counts = {}\n"
        "for dom, col in get_domain_collections().items():\n"
        "    with ChromaPaperStore(collection_name=col) as ps, "
        "ChromaChunkIndex(collection_name=chunk_cols[dom]) as ci:\n"
        "        counts[dom] = ps.count()\n"
        "with ChatStore():\n"
        "    pass\n"
        "print('Domain paper counts:', counts)\n"
    )
    subprocess.run([str(py_exe), "-c", init_code], cwd=str(BASE_DIR), check=True)

    if seed_domains:
        print("Seeding starter papers into empty domain collections (this downloads the local embedding model on first run)...")
        seed_code = (
            "from researchmate import ChromaPaperStore, get_domain_collections\n"
            "from researchmate.tools import search_academic_apis_tool\n"
            "seeds = " + repr(STARTER_SEED_QUERIES) + "\n"
            "for dom, col in get_domain_collections().items():\n"
            "    if dom not in seeds:\n"
            "        continue\n"
            "    with ChromaPaperStore(collection_name=col) as ps:\n"
            "        existing = ps.count()\n"
            "    if existing > 0:\n"
            "        print(f'  {dom}: already has {existing} paper(s), skipping seed.')\n"
            "        continue\n"
            "    print(f'  Seeding {dom}...')\n"
            "    try:\n"
            "        res = search_academic_apis_tool(query=seeds[dom], domain=dom, max_results=2)\n"
            "        upd = res['database_update']\n"
            "        print(f'    Added {upd[\"added_count\"]} paper(s), {upd[\"chunks_added\"]} chunk(s).')\n"
            "    except Exception as exc:\n"
            "        print(f'    Seed skipped ({exc}). App will still auto-populate on first question.')\n"
        )
        subprocess.run([str(py_exe), "-c", seed_code], cwd=str(BASE_DIR), check=True)


def run_tests(py_exe: Path) -> None:
    print("Running offline verification test suite...")
    subprocess.run(
        [str(py_exe), "-m", "unittest", "discover", "-s", "researchmate/tests", "-v"],
        cwd=str(BASE_DIR),
        check=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groq-key", default=None, help="Groq API key to save to .env")
    parser.add_argument("--model", default=None, help=f"Groq model (default: {DEFAULT_MODEL})")
    parser.add_argument("--skip-install", action="store_true", help="Skip pip install")
    parser.add_argument("--seed", action="store_true", help="Seed empty domain databases with starter papers")
    parser.add_argument("--skip-seed", action="store_true", help="Do not seed domain databases")
    parser.add_argument("--skip-tests", action="store_true", help="Skip offline unit test verification")
    parser.add_argument("--launch", action="store_true", help="Launch Streamlit immediately after setup")
    parser.add_argument("--non-interactive", action="store_true", help="Run without interactive prompts")
    args = parser.parse_args()

    ensure_supported_python()
    py_exe = ensure_venv()

    if not args.skip_install:
        install_requirements(py_exe)

    configure_env_interactive(
        provided_key=args.groq_key,
        provided_model=args.model,
        non_interactive=args.non_interactive,
    )

    should_seed = False
    if args.seed:
        should_seed = True
    elif not args.skip_seed and not args.non_interactive:
        ans = input(
            "Seed empty domain databases with starter academic papers now? [Y/n]: "
        ).strip().casefold()
        should_seed = ans in ("", "y", "yes")

    initialize_databases(py_exe, seed_domains=should_seed)

    if not args.skip_tests:
        run_tests(py_exe)

    print("\nSetup complete!")
    print(f"Start ResearchMate anytime with:\n  {py_exe} -m streamlit run app.py")

    launch_now = args.launch
    if not launch_now and not args.non_interactive:
        ans = input("Launch ResearchMate in your browser now? [Y/n]: ").strip().casefold()
        launch_now = ans in ("", "y", "yes")

    if launch_now:
        subprocess.run([str(py_exe), "-m", "streamlit", "run", "app.py"], cwd=str(BASE_DIR))


if __name__ == "__main__":
    main()
