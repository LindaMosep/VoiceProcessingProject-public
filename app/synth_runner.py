from __future__ import annotations

import asyncio
import time
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Iterable


class SynthesisError(RuntimeError):
    pass


@dataclass(frozen=True)
class SynthesisResult:
    output_dir: Path
    wav_path: Path
    png_path: Path
    alignment_json_path: Path | None


def _iter_files(path: Path, suffix: str) -> list[Path]:
    if not path.exists():
        return []
    return [p for p in path.iterdir() if p.is_file() and p.suffix.lower() == suffix.lower()]


def _snapshot_mtimes(paths: list[Path]) -> dict[str, float]:
    mtimes: dict[str, float] = {}
    for p in paths:
        try:
            mtimes[p.name] = p.stat().st_mtime
        except FileNotFoundError:
            continue
    return mtimes


def _find_first_file_recursive(root: Path, suffix: str) -> Path | None:
    if not root.exists():
        return None
    for p in root.rglob(f"*{suffix}"):
        if p.is_file():
            return p
    return None


async def _poll_until(predicate, timeout_seconds: float, interval_seconds: float):
    deadline = time.monotonic() + timeout_seconds
    while True:
        value = predicate()
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out while waiting for synthesis outputs")
        await asyncio.sleep(interval_seconds)


async def run_synthesis(
    *,
    python_exe: str,
    synth_script: str,
    workdir: Path,
    output_root: Path,
    text: str,
    restore_step: int,
    preprocess_yaml: str,
    model_yaml: str,
    train_yaml: str,
    process_timeout_seconds: float,
    poll_timeout_seconds: float,
    poll_interval_seconds: float,
) -> SynthesisResult:
    workdir = workdir.resolve()
    if not workdir.exists():
        raise SynthesisError(f"SYNTH_WORKDIR not found: {workdir}")

    output_root_abs = (workdir / output_root).resolve() if not output_root.is_absolute() else output_root.resolve()
    output_root_abs.mkdir(parents=True, exist_ok=True)

    wav_before = _snapshot_mtimes(_iter_files(output_root_abs, ".wav"))
    png_before = _snapshot_mtimes(_iter_files(output_root_abs, ".png"))
    started_at = time.time()

    args = [
        python_exe,
        synth_script,
        "--mode",
        "single",
        "--text",
        text,
        "--restore_step",
        str(restore_step),
        "-p",
        preprocess_yaml,
        "-m",
        model_yaml,
        "-t",
        train_yaml,
    ]

    proc = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(workdir),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=process_timeout_seconds)
    except asyncio.TimeoutError:
        proc.kill()
        raise SynthesisError(f"synthesize.py timed out after {process_timeout_seconds}s")

    if proc.returncode != 0:
        raise SynthesisError(
            "synthesize.py failed "
            f"(code={proc.returncode}).\nSTDOUT:\n{stdout.decode(errors='ignore')}\n\nSTDERR:\n{stderr.decode(errors='ignore')}"
        )

    def pick_pair() -> tuple[Path, Path, Path | None] | None:
        wavs_all = _iter_files(output_root_abs, ".wav")
        pngs_all = _iter_files(output_root_abs, ".png")
        jsons_all = _iter_files(output_root_abs, ".json")

        def changed(p: Path, before: dict[str, float]) -> bool:
            try:
                mtime = p.stat().st_mtime
            except FileNotFoundError:
                return False
            prev = before.get(p.name, 0.0)
            return (mtime > prev) and (mtime >= started_at - 2)

        wavs = [p for p in wavs_all if changed(p, wav_before)]
        pngs = [p for p in pngs_all if changed(p, png_before)]
        if not wavs or not pngs:
            return None

        wav_by_stem = {p.stem: p for p in wavs}
        png_by_stem = {p.stem: p for p in pngs}
        common_stems = set(wav_by_stem.keys()) & set(png_by_stem.keys())
        if not common_stems:
            # fallback: pick newest of each if stems don't match for some reason
            wav = max(wavs, key=lambda p: p.stat().st_mtime)
            png = max(pngs, key=lambda p: p.stat().st_mtime)
            # best-effort: look for an alignment json matching the wav stem
            align = next((p for p in jsons_all if p.name == f"{wav.stem}.alignment.json"), None)
            return (wav, png, align)

        def score(stem: str) -> float:
            return max(wav_by_stem[stem].stat().st_mtime, png_by_stem[stem].stat().st_mtime)

        best = max(common_stems, key=score)
        align = next((p for p in jsons_all if p.name == f"{best}.alignment.json"), None)
        return (wav_by_stem[best], png_by_stem[best], align)

    wav_path, png_path, align_path = await _poll_until(
        pick_pair, timeout_seconds=poll_timeout_seconds, interval_seconds=poll_interval_seconds
    )
    return SynthesisResult(
        output_dir=output_root_abs,
        wav_path=wav_path,
        png_path=png_path,
        alignment_json_path=align_path,
    )


def make_zip_bytes(*, wav_path: Path, png_path: Path, alignment_json_path: Path | None = None) -> bytes:
    buf = BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(wav_path, arcname=wav_path.name)
        zf.write(png_path, arcname=png_path.name)
        if alignment_json_path is not None and alignment_json_path.exists():
            zf.write(alignment_json_path, arcname=alignment_json_path.name)
    return buf.getvalue()
