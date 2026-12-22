"""Backends: ComfyUI for images and video, an OpenAI-compatible speech server for voice.

Workflows are API-format JSON templates with ``{{PLACEHOLDERS}}``; swap them for
the models you run (SDXL, FLUX, LTX, Wan...) without touching the tools.
"""
from __future__ import annotations

import asyncio
import copy
import json
import random
import re
from pathlib import Path
from typing import Any

import httpx

TEMPLATES = Path(__file__).parent / "workflows"


class BackendError(RuntimeError):
    pass


def fill(workflow: dict, values: dict[str, Any]) -> dict:
    wf = copy.deepcopy(workflow)

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str):
            m = re.fullmatch(r"\{\{(\w+)\}\}", x)
            if m:
                return values[m.group(1)]          # keep the value's type (ints stay ints)
            return re.sub(r"\{\{(\w+)\}\}", lambda mm: str(values[mm.group(1)]), x)
        return x
    try:
        return walk(wf)
    except KeyError as e:
        raise BackendError(f"workflow needs a value for {e.args[0]}") from None


def template(name: str, directory: Path | None = None) -> dict:
    wf = json.loads(((directory or TEMPLATES) / f"{name}.json").read_text(encoding="utf-8"))
    return {k: v for k, v in wf.items() if not k.startswith("_")}  # comments are not graph nodes


class Comfy:
    def __init__(self, url: str = "http://127.0.0.1:8188", client: httpx.AsyncClient | None = None,
                 poll_s: float = 1.0, timeout_s: float = 3600):
        self.url, self.poll_s, self.timeout_s = url.rstrip("/"), poll_s, timeout_s
        self.client = client or httpx.AsyncClient(timeout=60)

    async def upload(self, path: str | Path) -> str:
        p = Path(path)
        r = await self.client.post(f"{self.url}/upload/image", files={"image": (p.name, p.read_bytes())},
                                   data={"overwrite": "true"})
        r.raise_for_status()
        return r.json()["name"]

    async def run(self, workflow: dict, out_dir: str | Path) -> list[Path]:
        r = await self.client.post(f"{self.url}/prompt", json={"prompt": workflow})
        if r.status_code >= 400:
            raise BackendError(f"ComfyUI rejected the workflow: {r.text[:300]}")
        pid = r.json()["prompt_id"]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.timeout_s
        while loop.time() < deadline:
            hist = (await self.client.get(f"{self.url}/history/{pid}")).json()
            if pid in hist:
                entry = hist[pid]
                if entry.get("status", {}).get("status_str") == "error":
                    raise BackendError("generation failed inside ComfyUI")
                files = [f for out in entry.get("outputs", {}).values()
                         for kind in ("images", "gifs", "videos") for f in out.get(kind, [])
                         if f.get("type") == "output"]
                saved = []
                for f in files:
                    data = await self.client.get(f"{self.url}/view", params={
                        "filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": "output"})
                    dest = Path(out_dir) / f["filename"]
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data.content)
                    saved.append(dest)
                return saved
            await asyncio.sleep(self.poll_s)
        raise BackendError(f"timed out after {self.timeout_s}s")


class Speech:
    """Any OpenAI-compatible /v1/audio/speech endpoint (e.g. the companion local-speech server)."""

    def __init__(self, url: str = "http://127.0.0.1:8000/v1", client: httpx.AsyncClient | None = None):
        self.url = url.rstrip("/")
        self.client = client or httpx.AsyncClient(timeout=300)

    async def voices(self) -> list[str]:
        r = await self.client.get(self.url.removesuffix("/v1") + "/health")
        return r.json().get("voices", []) if r.status_code == 200 else []

    async def narrate(self, text: str, voice: str, out: Path, speed: float = 1.0) -> Path:
        r = await self.client.post(f"{self.url}/audio/speech", json={"input": text, "voice": voice,
                                                                      "response_format": "mp3", "speed": speed})
        if r.status_code >= 400:
            raise BackendError(f"speech server: {r.text[:200]}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(r.content)
        return out


def seed(value: int | None) -> int:
    return value if value is not None else random.randint(0, 2**31 - 1)
