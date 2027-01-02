"""HTTP routes for swing analyses, mounted by the app under /api/swings."""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..config import MAX_UPLOAD_MB
from ..jobs import NotFound
from ..drills import recommend
from ..storage import read_json
from ..video_io import ALLOWED_EXTENSIONS
from .coaching import LLMUnavailable, claude_report
from .jobs import SwingJobs
from .pipeline import Options, recompute_with_events
from .reference import ReferenceMissing, get_reference

KEYFRAME_RE = re.compile(r"^(lift|load|fp|contact)\.jpg$")
CHUNK = 1 << 20


class EventEdit(BaseModel):
    lift: int | None = Field(default=None, ge=0)
    load: int | None = Field(default=None, ge=0)
    fp: int | None = Field(default=None, ge=0)
    contact: int | None = Field(default=None, ge=0)


class Rerun(BaseModel):
    """Options to change for a re-run; the ones left out keep their value, null clears one."""
    model_config = ConfigDict(extra="forbid")
    bats: str | None = None
    alignment: str | None = None
    model: str | None = None
    capture_fps: float | None = None
    trim_start_s: float | None = None
    trim_end_s: float | None = None
    height_cm: float | None = None
    weight_kg: float | None = None
    bat_speed_mph: float | None = None
    bat_length_in: float | None = None
    level: str | None = None
    label: str | None = None


Share = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class BatMark(BaseModel):
    """Both ends of the bat in one frame, as fractions of the picture's width and height."""
    model_config = ConfigDict(extra="forbid")
    sample: int = Field(ge=0)
    tip: tuple[Share, Share]
    knob: tuple[Share, Share]


class BatMarks(BaseModel):
    model_config = ConfigDict(extra="forbid")
    marks: list[BatMark] = Field(max_length=60)


def _num(v: str | None) -> float | None:
    if v is None or str(v).strip() == "":
        return None
    try:
        return float(v)
    except ValueError:
        raise HTTPException(422, f"not a number: {v!r}") from None


def reference_status() -> dict:
    """For /api/health: whether the hitting reference bundle is built."""
    try:
        ref = get_reference()
        return {"ok": True, "built_utc": ref.bundle["built_utc"], "models": ref.models is not None}
    except ReferenceMissing as exc:
        return {"ok": False, "error": str(exc)}


def make_router(jobs: SwingJobs) -> APIRouter:
    r = APIRouter(prefix="/api/swings", tags=["swings"])

    def meta_or_404(swing_id: str) -> dict:
        try:
            return jobs.meta(swing_id)
        except NotFound:
            raise HTTPException(404, "swing analysis not found") from None

    @r.get("/reference")
    def reference() -> dict:
        try:
            return get_reference().summary()
        except ReferenceMissing as exc:
            raise HTTPException(503, str(exc)) from None

    @r.get("")
    def list_swings() -> list[dict]:
        return [m | {"outdated": jobs.outdated(m)} for m in jobs.list()]

    @r.post("", status_code=202)
    async def create_swing(
        file: UploadFile = File(...),
        bats: str = Form("auto"), alignment: str = Form("square"), model: str = Form("full"),
        capture_fps: str | None = Form(None), trim_start_s: str | None = Form(None), trim_end_s: str | None = Form(None),
        height_cm: str | None = Form(None), weight_kg: str | None = Form(None), bat_speed_mph: str | None = Form(None),
        bat_length_in: str | None = Form(None),
        level: str | None = Form(None), label: str = Form(""),
    ) -> dict:
        try:
            get_reference()
        except ReferenceMissing as exc:
            raise HTTPException(503, str(exc)) from None
        name = Path(file.filename or "upload").name
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"unsupported file type {suffix or '(none)'}; use {', '.join(sorted(ALLOWED_EXTENSIONS))}")
        try:
            opts = Options(bats=bats, alignment=alignment, model=model, capture_fps=_num(capture_fps),
                           trim_start_s=_num(trim_start_s), trim_end_s=_num(trim_end_s), height_cm=_num(height_cm),
                           weight_kg=_num(weight_kg), bat_speed_mph=_num(bat_speed_mph),
                           bat_length_in=_num(bat_length_in),
                           level=level or None, label=label).validate()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

        swing_id, d = jobs.create(name, suffix, opts)
        dest = d / f"input{suffix}"
        limit = MAX_UPLOAD_MB * CHUNK
        written = 0
        try:
            with dest.open("wb") as out:
                while chunk := await file.read(CHUNK):
                    written += len(chunk)
                    if written > limit:
                        raise HTTPException(413, f"file is larger than {MAX_UPLOAD_MB} MB")
                    out.write(chunk)
            if written == 0:
                raise HTTPException(422, "the uploaded file is empty")
        except BaseException:
            shutil.rmtree(d, ignore_errors=True)
            raise
        finally:
            await file.close()
        jobs._write_meta(swing_id, size_bytes=written)
        jobs.submit(swing_id)
        return {"id": swing_id}

    @r.get("/{swing_id}")
    def get_swing(swing_id: str) -> dict:
        meta = meta_or_404(swing_id)
        out = {"meta": meta}
        rp = jobs.path(swing_id) / "result.json"
        if meta.get("status") == "done" and rp.exists():
            out["result"] = read_json(rp)
            out["result"]["drills"] = recommend("swing", out["result"])
            out["outdated"] = jobs.outdated(meta, out["result"])
        return out

    @r.delete("/{swing_id}", status_code=204)
    def delete_swing(swing_id: str) -> None:
        meta_or_404(swing_id)
        try:
            jobs.delete(swing_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    @r.post("/{swing_id}/events")
    def edit_events(swing_id: str, body: EventEdit) -> dict:
        return _recompute(swing_id, body.model_dump(), None)

    @r.post("/{swing_id}/bat")
    def mark_bat(swing_id: str, body: BatMarks) -> dict:
        """Bats marked by hand replace what was found in those frames; an empty list takes the marks back."""
        return _recompute(swing_id, {}, body.marks)

    def _recompute(swing_id: str, events: dict, marks: list[BatMark] | None) -> dict:
        meta_or_404(swing_id)
        with jobs.lock(swing_id):
            meta = meta_or_404(swing_id)
            if meta.get("status") != "done":
                raise HTTPException(409, "analysis is not finished")
            d = jobs.path(swing_id)
            before = read_json(d / "result.json")
            outdated = jobs.outdated(meta, before)
            extra = {}
            if marks is not None:
                w, h = before["video"]["analysis_size"]
                extra["marks"] = [{"sample": m.sample, "tip": [m.tip[0] * w, m.tip[1] * h], "knob": [m.knob[0] * w, m.knob[1] * h]}
                                  for m in marks]
            try:
                result = recompute_with_events(d, Options.from_dict(meta["options"]), d / meta["input_file"],
                                               events, **extra)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from None
            jobs.update_summary(swing_id, result)
            if outdated:                            # the new numbers still stand on the old version's pose estimation
                jobs._write_meta(swing_id, old_pose=True)
            result = result | {"drills": recommend("swing", result)}
            return {"meta": jobs.meta(swing_id), "result": result, "outdated": outdated}

    @r.post("/{swing_id}/rerun", status_code=202)
    def rerun(swing_id: str, body: Rerun | None = None) -> dict:
        """Analyse the stored clip again, e.g. with the real capture rate, or after an update of the app. Event
        corrections and the Claude report belong to the old run and are discarded."""
        meta = meta_or_404(swing_id)
        changes = body.model_dump(exclude_unset=True) if body else {}
        for k in ("bats", "alignment", "model"):
            if changes.get(k, "") is None:          # these have no "not given" value
                del changes[k]
        try:
            opts = Options.from_dict(meta["options"] | changes)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        try:
            jobs.rerun(swing_id, opts)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return {"id": swing_id}

    @r.post("/{swing_id}/report")
    def make_report(swing_id: str) -> dict:
        meta = meta_or_404(swing_id)
        if meta.get("status") != "done":
            raise HTTPException(409, "analysis is not finished")
        result = read_json(jobs.path(swing_id) / "result.json")
        try:
            report = claude_report(result)
        except LLMUnavailable as exc:
            raise HTTPException(503, f"Claude report unavailable: {exc}") from None
        try:
            return jobs.add_report(swing_id, result, report)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None

    @r.get("/{swing_id}/overlay.mp4")
    def overlay(swing_id: str) -> FileResponse:
        meta_or_404(swing_id)
        p = jobs.path(swing_id) / "overlay.mp4"
        if not p.exists():
            raise HTTPException(404, "overlay not rendered")
        return FileResponse(p, media_type="video/mp4")

    @r.get("/{swing_id}/keyframes/{name}")
    def keyframe(swing_id: str, name: str) -> FileResponse:
        meta_or_404(swing_id)
        if not KEYFRAME_RE.match(name):
            raise HTTPException(404, "unknown key frame")
        p = jobs.path(swing_id) / "keyframes" / name
        if not p.exists():
            raise HTTPException(404, "key frame not rendered")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    return r
