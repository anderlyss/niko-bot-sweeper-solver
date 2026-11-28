"""Application settings loaded from ``NIKO_*`` environment variables."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Values come from the environment with the ``NIKO_`` prefix and, when present, a local
    ``.env`` file. Importing this module never creates directories or opens databases.
    """

    model_config = SettingsConfigDict(
        env_prefix="NIKO_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/niko.db"
