from __future__ import annotations

import asyncio
import re

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .settings import settings
from .synth_runner import SynthesisError, make_zip_bytes, run_synthesis

app = FastAPI(title="Synthesis API")

synth_lock = asyncio.Lock()


def _parse_origins(value: str) -> list[str]:
    value = (value or "").strip()
    if not value or value == "*":
        return ["*"]
    return [v.strip() for v in value.split(",") if v.strip()]


_origins = _parse_origins(settings.cors_allow_origins)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


def _safe_filename(text: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", text.strip())
    return (name[:60] or "result")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/synthesize")
async def synthesize(req: SynthesizeRequest):
    try:
        if synth_lock.locked():
            raise HTTPException(status_code=429, detail="Synthesis already in progress")

        async with synth_lock:
            result = await run_synthesis(
                python_exe=settings.python_exe,
                synth_script=settings.synth_script,
                workdir=settings.synth_workdir,
                output_root=settings.output_root,
                text=req.text,
                restore_step=settings.restore_step,
                preprocess_yaml=settings.preprocess_yaml,
                model_yaml=settings.model_yaml,
                train_yaml=settings.train_yaml,
                process_timeout_seconds=settings.process_timeout_seconds,
                poll_timeout_seconds=settings.poll_timeout_seconds,
                poll_interval_seconds=settings.poll_interval_seconds,
            )

            zip_bytes = make_zip_bytes(
                wav_path=result.wav_path,
                png_path=result.png_path,
                alignment_json_path=result.alignment_json_path,
            )
            filename = f"{_safe_filename(req.text)}.zip"
            return Response(
                content=zip_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": f"attachment; filename=\"{filename}\""},
            )
    except (SynthesisError, TimeoutError) as e:
        raise HTTPException(status_code=500, detail=str(e))
