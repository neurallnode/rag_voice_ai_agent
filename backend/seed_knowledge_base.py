"""Rebuild the restaurant knowledge base from the files in ../knowledge_base.

Each .txt file is one menu category. Its first two lines must be:
    CATEGORY: <name shown in the dropdown>
    DESCRIPTION: <short description>
Files are loaded in filename order, which is also the dropdown order.

Usage (with the backend running on port 8000):
    .venv\\Scripts\\python seed_knowledge_base.py

This DELETES every existing category, document and chunk for the tenant,
then creates the categories again and uploads (embeds) each file.
"""
import asyncio
from pathlib import Path

import httpx

from app import database
from app.config import settings
from app.database import close_mongo_connection, connect_to_mongo

API = "http://127.0.0.1:8000/api/v1"
KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def parse_header(path: Path) -> tuple[str, str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or not lines[0].startswith("CATEGORY:") or not lines[1].startswith("DESCRIPTION:"):
        raise ValueError(f"{path.name}: first two lines must be 'CATEGORY: ...' and 'DESCRIPTION: ...'")
    return lines[0].split(":", 1)[1].strip(), lines[1].split(":", 1)[1].strip()


async def wipe_existing() -> None:
    await connect_to_mongo()
    db = database.database
    ids = [e["_id"] async for e in db.equipment.find({"tenant_id": settings.TENANT_ID}, {"_id": 1})]
    if ids:
        await db[settings.DOCUMENT_CHUNKS_COLLECTION].delete_many({"equipment_id": {"$in": ids}})
        await db.documents_metadata.delete_many({"equipment_id": {"$in": ids}})
        await db.equipment.delete_many({"_id": {"$in": ids}})
    await close_mongo_connection()
    print(f"Removed {len(ids)} old categories")


def upload_all() -> None:
    files = sorted(KB_DIR.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files found in {KB_DIR}")
    headers = [(f, *parse_header(f)) for f in files]  # validate every file before changing anything
    with httpx.Client(timeout=300) as client:
        for path, name, description in headers:
            r = client.post(f"{API}/equipment/", json={
                "name": name, "description": description, "tenant_id": settings.TENANT_ID,
            })
            r.raise_for_status()
            category_id = r.json()["_id"]
            r = client.post(
                f"{API}/equipment/{category_id}/documents",
                files={"files": (path.name, path.read_bytes(), "text/plain")},
            )
            r.raise_for_status()
            ok = r.json().get("count", 0) == 1
            print(f"{'OK ' if ok else 'FAILED'} {name}  ({path.name})")


if __name__ == "__main__":
    for f in sorted(KB_DIR.glob("*.txt")):
        parse_header(f)
    asyncio.run(wipe_existing())
    upload_all()
