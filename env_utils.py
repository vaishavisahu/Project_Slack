import logging
import os
from pathlib import Path

from dotenv import load_dotenv


def load_env() -> None:
    """
    Loads environment variables from .env (if present/readable).

    Why do we do this?
    - It keeps secrets (tokens/keys) out of code.
    - It keeps your Terminal commands simple: you just run python files.
    """
    env_path = Path(__file__).with_name(".env")
    try:
        load_dotenv(dotenv_path=env_path)
    except PermissionError:
        # Some sandboxed environments block reading .env; your local machine should be fine.
        logging.warning("Could not read %s (permission denied). Using existing environment variables.", env_path)


def require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


