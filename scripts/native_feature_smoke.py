"""Exercise a disposable native Geist package without weights or API keys."""

import argparse
import re
import secrets
import time
from pathlib import Path

import httpx
from PIL import Image, ImageDraw, ImageFont

from scripts.document_fixtures import document


def write_fixtures(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    for kind in ("docx", "xlsx", "pdf"):
        (directory / f"sample.{kind}").write_bytes(document(kind, f"orchard {kind}"))
    code = "".join(secrets.choice("23456789") for _ in range(6))
    image = Image.new("RGB", (800, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 70), code, font=ImageFont.load_default(size=110), fill="black")
    color = secrets.choice(("red", "blue", "green"))
    draw.ellipse((530, 75, 680, 225), fill=color)
    image.save(directory / "sample.png")
    print(f"Expected digits {code}. After restart ask for the circle color ({color}).")


def verify(client, *, process_job=None):
    for kind in ("docx", "xlsx", "pdf"):
        keyword = "orchard" + secrets.token_hex(5)
        upload = client.post(
            "/api/v1/files/upload", files={"file": (f"sample.{kind}", document(kind, keyword))}
        )
        upload.raise_for_status()
        key = upload.json()["file_id"]
        if process_job:
            process_job()
        deadline = time.monotonic() + 40
        while True:
            status = client.get(f"/api/v1/files/{key}/status")
            status.raise_for_status()
            state = status.json()["processing_status"]
            if state == "searchable":
                break
            if state not in ("waiting", "processing") or time.monotonic() > deadline:
                raise RuntimeError(f"{kind} processing failed ({state})")
            time.sleep(0.25)
        found = client.post("/api/v1/files/search", params={"query": keyword})
        found.raise_for_status()
        if not any(
            item["file_id"] == key and keyword in item["excerpt"] for item in found.json()["files"]
        ):
            raise RuntimeError(f"{kind} content search failed")

    created = client.post(
        "/api/v1/workflows/",
        json={
            "name": "Preflight",
            "steps": [
                {"step_name": "Start", "step_type": "trigger"},
                {"step_name": "Write", "step_type": "llm"},
            ],
        },
    )
    created.raise_for_status()
    url = f"/api/v1/workflows/{created.json()['workflow_id']}/run"
    for background in (False, True):
        rejected = client.post(url, params={"background": background})
        if rejected.status_code != 400 or "Write (llm)" not in rejected.json()["detail"]:
            raise RuntimeError("Unsupported workflow step was not identified")
    # A clean workspace has no installed vision model. Do not trigger a download.
    check = client.post("/agent/vision/preflight", json={"agent_type": "LOCALAGENT"})
    if check.status_code != 422 or "vision-capable" not in check.json()["detail"]:
        raise RuntimeError("Vision readiness did not reject a missing local model")
    invalid = client.post("/agent/complete_text_stream", json={"prompt": "test", "images": ["bad"]})
    if invalid.status_code != 422 or "PNG" not in invalid.json()["detail"]:
        raise RuntimeError("Invalid image accepted")
    print("Document search, workflow rejection and vision guards passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--origin", help="Fresh, disposable loopback server")
    group.add_argument("--fixtures", type=Path)
    args = parser.parse_args()
    if args.fixtures:
        write_fixtures(args.fixtures)
        return
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", args.origin):
        parser.error("Expected a managed IPv4 loopback origin")
    with httpx.Client(base_url=args.origin, timeout=15, trust_env=False) as client:
        verify(client)


if __name__ == "__main__":
    main()
