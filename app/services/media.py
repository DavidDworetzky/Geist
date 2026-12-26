"""Workspace-scoped local generation, independent from the general job worker."""

import contextlib
import errno
import hashlib
import json
import logging
import re
import secrets
import shutil
import sys
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import defer

from agents.models.chat_result import WorkArtifact
from app.models.database.chat_session import ChatSession, lock_chat_for_append
from app.models.database.database import SessionLocal
from app.models.database.media import MediaJob
from app.models.database.user_settings import get_user_settings
from app.services import media_runtime as native
from app.services import video_loras
from app.services.privacy_policy import get_workspace_privacy_mode


ACTIVE = ("waiting_for_device", "loading", "generating", "encoding")
PENDING = ("queued", *ACTIVE)
LOCAL_TOOLS = {"image.generate_local": "flux-klein-4b", "video.generate_local": "wan-1.3b"}
_lock = threading.RLock()
_changed = threading.Event()
_stop = threading.Event()
_worker: threading.Thread | None = None
_cancel: dict[str, threading.Event] = {}
_install: dict[str, dict] = {}
_install_stop = threading.Event()
_device = threading.Condition()
_text_users = 0
_rendering = False
_share_text = False


class MediaBusyError(RuntimeError):
    pass


def rendering() -> bool:
    with _device:
        return _rendering


@contextlib.contextmanager
def text_turn(local: bool):
    global _text_users
    if not local:
        yield
        return
    with _device:
        if _rendering and not _share_text:
            raise MediaBusyError("Local media is using the GPU. Wait or cancel generation.")
        _text_users += 1
    try:
        yield
    finally:
        with _device:
            _text_users -= 1
            _device.notify_all()


@contextlib.contextmanager
def reserve_device(cancel: threading.Event):
    global _rendering, _share_text
    with _device:
        while _text_users:
            native.check(cancel)
            _device.wait(0.5)
        native.check(cancel)
        _share_text = native.has_text_headroom()
        _rendering = True
    try:
        from app.main import release_idle_text_for_media

        if not _share_text:
            release_idle_text_for_media()
        yield
    finally:
        with _device:
            _rendering = False
            _share_text = False
            _device.notify_all()


def selected(workspace: int, kind: str) -> str | None:
    try:
        settings = get_user_settings(workspace)
    except OperationalError:
        # Tool discovery also runs before the workspace schema is initialized.
        return None
    return getattr(settings, kind + "_model", None)


def available(workspace: int, model: str) -> bool:
    if model != "online" and not native.ready(model):
        return False
    kind = "image" if model == "online" else native.MODELS[model][0]
    return selected(workspace, kind) == model


def catalog() -> list[dict]:
    with _lock:
        result = []
        for model, (kind, title, keys) in native.MODELS.items():
            supported = native.supported()
            files = native.components(model) if supported else keys
            result.append(
                dict(
                    id=model,
                    kind=kind,
                    title=title,
                    sizes=native.PROFILES[model].model_json_schema()["properties"]["size"]["enum"],
                    defaults=native.defaults(model),
                    supported=supported,
                    installed=native.ready(model),
                    bytes=sum(native.PINS[k][1] for k in files),
                    missing=sum(
                        native.PINS[k][1] for k in files if not native.component(k).exists()
                    ),
                    components=[native.PINS[k][0].split("/")[-1] for k in files],
                    **_install.get(model, {}),
                )
            )
        return result


def install(model: str) -> None:
    if not native.supported():
        raise ValueError("Requires NVIDIA on Windows or Linux, or Apple Silicon")
    with _lock:
        if any(m.get("installing") for m in _install.values()):
            raise ValueError("Another install is active")
        native.root().mkdir(parents=True, exist_ok=True)
        missing = sum(
            native.PINS[k][1] for k in native.components(model) if not native.component(k).exists()
        )
        if shutil.disk_usage(native.root()).free < missing + 5 * 1024**3:
            raise ValueError("Insufficient disk space including 5 GB for rendering")
        _install_stop.clear()
        state = _install[model] = {"installing": True, "received": 0}

    def run():
        key = "manifest"
        total = 0

        def progress(done: int):
            with _lock:
                state["received"] = total + done

        try:
            for key in native.components(model):
                native.check(_install_stop)
                if key == native.MODELS[model][2][0]:
                    native.check_runtime(_install_stop)
                native.download(key, _install_stop, progress)
                total += native.PINS[key][1]
        except InterruptedError:
            pass
        except native.DeviceUnavailableError as exc:
            state["error"] = str(exc)
        except Exception as exc:
            # URLs, paths and prompts can appear in exception strings and native output.
            logging.getLogger(__name__).error(
                "Media install failed for %s at %s (%s)", model, key, type(exc).__name__
            )
            state["error"] = (
                "Download or verification failed. Check storage and network, then retry."
            )
        finally:
            with _lock:
                state["installing"] = False

    threading.Thread(target=run, daemon=True, name="media-install").start()


def cancel_install(model: str) -> None:
    with _lock:
        if _install.get(model, {}).get("installing"):
            _install_stop.set()


def remove(model: str) -> None:
    with _lock, SessionLocal() as db:
        if (
            any(m.get("installing") for m in _install.values())
            or db.query(MediaJob.id)
            .filter(
                MediaJob.model == model,
                (MediaJob.status.in_(PENDING) | MediaJob.id.in_(list(_cancel))),
            )
            .first()
        ):
            raise ValueError("Finish or cancel pending work first")
        for key in native.MODELS[model][2]:
            native.invalidate_verified(key)
            native.component(key).unlink(missing_ok=True)
            native.component(key).with_suffix(".part").unlink(missing_ok=True)
        _install.pop(model, None)


def remove_lora(workspace: int, model: str, identifier: str) -> video_loras.Library:
    with _lock, SessionLocal() as db:
        pending = (
            db.query(MediaJob)
            .filter_by(user_id=workspace, model=model)
            .filter(MediaJob.status.in_(PENDING))
        )
        for row in pending:
            try:
                recipe = json.loads(row.recipe)
                if not isinstance(recipe, dict):
                    raise ValueError("Invalid recipe")
                stack = video_loras.Stack(loras=recipe.get("loras", []))
            except (ValueError, TypeError, RecursionError):
                raise ValueError(
                    "Cannot verify a pending recipe. Finish or cancel the job first."
                ) from None
            if any(a.id == identifier for a in stack.loras):
                raise ValueError("Finish or cancel jobs using this LoRA first")
        return video_loras.remove(workspace, model, identifier)


def public(row: MediaJob, detail: bool = False, *, local: bool = False) -> dict:
    data = {
        "id": row.id,
        "model": row.model,
        "kind": native.MODELS[row.model][0],
        "chat_id": row.chat_id,
        "status": row.status,
        "error": row.error,
        "created": row.created.isoformat() + "Z",
        "bytes": row.size,
    }
    if detail:
        try:
            data["recipe"] = json.loads(row.recipe)
        except (ValueError, RecursionError):
            data["recipe"] = None
        if isinstance(data["recipe"], dict) and not local and data["recipe"].pop("loras", None):
            data["private_loras"] = True
        if isinstance(data["recipe"], dict) and data["recipe"].get("loras"):
            names = {
                e.id: e.name
                for e in video_loras.library(row.user_id, row.model, display_only=True).entries
            }
            data["lora_names"] = {
                a["id"]: names.get(a["id"], "Missing LoRA") for a in data["recipe"]["loras"]
            }
    return data


def card(job: dict) -> WorkArtifact:
    return WorkArtifact(id=job["id"], kind="media_job", mime_type="application/json", sha256="")


def submit(
    workspace: int,
    key: str,
    model: str,
    options: native.Prompt,
    chat_id: int | None,
    run_id: str | None = None,
    *,
    local_operator: bool = False,
) -> dict:
    if model == video_loras.MODEL and not local_operator:
        if getattr(options, "loras", None):
            raise ValueError("Only the local operator can select LoRAs")
        # Bind the idempotency hash to Off before looking up previous jobs.
        options = options.model_copy(update={"loras": []})
    digest = hashlib.sha256(
        json.dumps([model, options.model_dump(), chat_id], sort_keys=True).encode()
    ).hexdigest()
    request_key = hashlib.sha256(key.encode()).hexdigest()
    with _lock, SessionLocal() as db:
        previous = db.query(MediaJob).filter_by(user_id=workspace, request_key=request_key).first()
        if previous:
            if previous.request_hash != digest:
                raise ValueError("Submission ID was already used")
            return public(previous)
        if not native.ready(model):
            raise ValueError("Install this local model first")
        if db.query(MediaJob).filter(MediaJob.status.in_(PENDING)).count() >= 8:
            raise ValueError("Media queue is full")
        if model == video_loras.MODEL and getattr(options, "loras", None) != []:
            stack = video_loras.library(workspace, model).resolve(getattr(options, "loras", None))
            options = options.model_copy(update={"loras": stack})
        spec = native.recipe(model, options, secrets.randbits(31))
        now = datetime.now(UTC).replace(tzinfo=None)
        row = MediaJob()
        row.id = uuid.uuid4().hex
        row.user_id = workspace
        row.model = model
        row.status = "queued"
        row.created = now
        row.recipe = json.dumps(spec)
        row.request_key = request_key
        row.request_hash = digest
        row.chat_id = chat_id
        row.run_id = run_id
        if run_id is None:
            local_only = get_workspace_privacy_mode(workspace_id=workspace) == "local_only"
            chat: ChatSession | None
            if chat_id is None:
                chat = ChatSession(
                    user_id=workspace, create_date=now, chat_history="[]", memory_enabled=False
                )
                db.add(chat)
                db.flush()
            else:
                chat = lock_chat_for_append(db, chat_id, workspace=workspace)
                if not chat:
                    raise ValueError("Unknown chat")
            if local_only:
                chat.local_only_taint = True
            row.chat_id = chat.chat_session_id
            history = json.loads(chat.chat_history or "[]")
            # Never put a direct creation prompt in subsequent provider context.
            history.append(
                {
                    "user": f"Create local {spec['kind']}",
                    "ai": "",
                    "turn_id": uuid.uuid4().hex,
                    "timestamp": now.isoformat() + "Z",
                    "artifacts": [card(public(row)).to_dict()],
                }
            )
            chat.chat_history = json.dumps(history)
            chat.update_date = now
        db.add(row)
        data = public(row)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            winner = (
                db.query(MediaJob).filter_by(user_id=workspace, request_key=request_key).first()
            )
            if not winner:
                raise
            if winner.request_hash != digest:
                raise ValueError("Submission ID was already used") from None
            return public(winner)
        start()
        _changed.set()
        return data


def cancel(workspace: int, job_id: str) -> None:
    with _lock, SessionLocal() as db:
        row = db.query(MediaJob).filter_by(user_id=workspace, id=job_id).first()
        if not row:
            raise KeyError(job_id)
        if row.status in PENDING:
            row.status = "cancelled"
            db.commit()
            if job_id in _cancel:
                _cancel[job_id].set()


def delete_job(workspace: int, job_id: str) -> None:
    """Delete a finished media job and its files while holding the queue lock."""
    staged_delete: Path | None = None
    with _lock, SessionLocal() as db:
        row = (
            db.query(MediaJob)
            .options(defer(MediaJob.recipe))
            .filter_by(user_id=workspace, id=job_id)
            .first()
        )
        if not row:
            raise KeyError(job_id)
        if row.status in PENDING or job_id in _cancel:
            raise ValueError("Cancel generation first")
        asset_dir = output(job_id)
        if asset_dir.is_symlink():
            asset_dir.unlink()
        elif asset_dir.exists():
            staged_delete = asset_dir.with_suffix(".deleting")
            if staged_delete.exists():
                shutil.rmtree(staged_delete)
            try:
                asset_dir.rename(staged_delete)
            except OSError as exc:
                raise OSError("Close playback and retry deletion") from exc
        db.delete(row)
        try:
            db.commit()
        except Exception:
            db.rollback()
            if staged_delete is not None and staged_delete.exists() and not asset_dir.exists():
                with contextlib.suppress(OSError):
                    staged_delete.rename(asset_dir)
            raise
    if staged_delete is not None:
        shutil.rmtree(staged_delete, ignore_errors=True)


def output(job_id: str) -> Path:
    return native.root() / "assets" / uuid.UUID(job_id).hex


def _process(job_id: str, spec: dict, cancelled: threading.Event, workspace: int) -> None:
    dest = output(job_id)
    temp = dest.with_suffix(".partial")

    def stage(status: str, error: str | None = None):
        with _lock, SessionLocal() as db:
            row = db.get(MediaJob, job_id)
            if not row or row.status not in ACTIVE:
                return
            if status == "succeeded":
                native.check(cancelled)
                temp.replace(dest)
                row.size = sum(p.stat().st_size for p in dest.iterdir())
            row.status = status
            row.error = error
            db.commit()

    try:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with reserve_device(cancelled):
            stage("loading")
            native.render(spec, temp, cancelled, stage, workspace=workspace)
            stage("succeeded")
    except InterruptedError:
        stage("interrupted" if _stop.is_set() else "cancelled")
    except TimeoutError:
        stage("failed", "Native generation timed out. Try fewer steps or a shorter clip.")
    except Exception as exc:
        logging.getLogger(__name__).error(
            "Render %s failed for %s (%s)", job_id, spec.get("model"), type(exc).__name__
        )
        stage(
            "failed",
            str(exc)
            if isinstance(exc, RuntimeError | ValueError)
            else "Local rendering failed. Check storage and repair the model.",
        )
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        with _lock:
            _cancel.pop(job_id, None)


def _claim_worker(lock) -> None:
    if sys.platform == "win32":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _consume() -> None:
    # The desktop server owns a single worker. A process lock also fences
    # recovery when multiple ASGI processes share the same local data root.
    with (native.root() / "worker.lock").open("a+b") as lock:
        waiting = False
        while True:
            try:
                _claim_worker(lock)
                break
            except OSError as exc:
                if exc.errno not in {errno.EAGAIN, errno.EACCES, errno.EDEADLK}:
                    raise
                if not waiting:
                    logging.getLogger(__name__).info("Another process owns the media queue")
                    waiting = True
                if _stop.wait(3):
                    return
        recovering = True
        while not _stop.is_set():
            try:
                if recovering:
                    _recover()
                    recovering = False
                if not _consume_next():
                    _changed.wait(3)
                    _changed.clear()
            except Exception:
                logging.getLogger(__name__).exception("Media worker error, retrying recovery")
                recovering = True
                _stop.wait(3)


def _recover() -> None:
    # The process lock excludes any live render under this asset root.
    assets_dir = native.root() / "assets"
    for partial in assets_dir.glob("*.partial"):
        if re.fullmatch(r"[0-9a-f]{32}\.partial", partial.name) and not partial.is_symlink():
            shutil.rmtree(partial, ignore_errors=True)
    with _lock, SessionLocal() as db:
        for pending_delete in assets_dir.glob("*.deleting"):
            if (
                not re.fullmatch(r"[0-9a-f]{32}\.deleting", pending_delete.name)
                or pending_delete.is_symlink()
            ):
                continue
            job_id = pending_delete.stem
            existing_job = db.query(MediaJob.id).filter_by(id=job_id).first()
            restored_dir = output(job_id)
            if existing_job and not restored_dir.exists():
                with contextlib.suppress(OSError):
                    pending_delete.rename(restored_dir)
            else:
                shutil.rmtree(pending_delete, ignore_errors=True)
        for row in (
            db.query(MediaJob).options(defer(MediaJob.recipe)).filter(MediaJob.status.in_(ACTIVE))
        ):
            path = output(row.id)
            if path.is_dir():
                row.status = "succeeded"
                row.size = sum(p.stat().st_size for p in path.iterdir())
            else:
                row.status = "interrupted"
        db.commit()


def _consume_next() -> bool:
    with _lock, SessionLocal() as db:
        queued = db.scalar(
            select(MediaJob)
            .options(defer(MediaJob.recipe))
            .filter_by(status="queued")
            .order_by(MediaJob.created)
            .limit(1)
        )
        if not queued:
            return False
        job_id, workspace = queued.id, queued.user_id
        try:
            spec = json.loads(queued.recipe)
            if not isinstance(spec, dict):
                raise ValueError("Malformed recipe")
        except (ValueError, RecursionError):
            queued.status = "failed"
            queued.error = "Unable to read the saved recipe. Check local storage."
            db.commit()
            return True
        queued.status = "waiting_for_device"
        db.commit()
        cancelled = _cancel[job_id] = threading.Event()
    from app.models.database.geist_user import profile_scope

    with profile_scope(int(workspace)):
        _process(job_id, spec, cancelled, workspace)
    return True


def start() -> None:
    global _worker
    with _lock:
        if not native.root().is_dir() or (_worker and _worker.is_alive()):
            return
        _stop.clear()
        _worker = threading.Thread(target=_consume, daemon=True, name="media-worker")
        _worker.start()


def stop() -> None:
    with _lock:
        _install_stop.set()
        _stop.set()
        _changed.set()
        for event in _cancel.values():
            event.set()
    if _worker:
        _worker.join(timeout=10)
