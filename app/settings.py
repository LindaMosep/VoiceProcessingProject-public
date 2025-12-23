from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Optional at import-time so the app can boot without a .env.
    # If left as default, synthesis will fail with a clear error message.
    synth_workdir: Path = Field(default=Path("."), alias="SYNTH_WORKDIR")
    python_exe: str = Field(default="python", alias="PYTHON_EXE")
    synth_script: str = Field(default="FastSpeech2/synthesize.py", alias="SYNTH_SCRIPT")
    output_root: Path = Field(default=Path("FastSpeech2/output/result/LJSpeech"), alias="OUTPUT_ROOT")

    restore_step: int = Field(default=155000, alias="RESTORE_STEP")
    preprocess_yaml: str = Field(default="FastSpeech2/config/LJSpeech/preprocess.yaml", alias="PREPROCESS_YAML")
    model_yaml: str = Field(default="FastSpeech2/config/LJSpeech/model.yaml", alias="MODEL_YAML")
    train_yaml: str = Field(default="FastSpeech2/config/LJSpeech/train.yaml", alias="TRAIN_YAML")

    process_timeout_seconds: float = Field(default=600, alias="PROCESS_TIMEOUT_SECONDS")
    poll_timeout_seconds: float = Field(default=120, alias="POLL_TIMEOUT_SECONDS")
    poll_interval_seconds: float = Field(default=0.5, alias="POLL_INTERVAL_SECONDS")

    # Comma-separated list or "*" for any origin (dev)
    cors_allow_origins: str = Field(default="*", alias="CORS_ALLOW_ORIGINS")


settings = Settings()
