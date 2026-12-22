"""A small library of people (or characters) so the same face appears across images and shots.

Save one or more reference photos under a name; tools that accept ``people=["anna"]``
pass those references to the workflow (IP-adapter / reference-latent style nodes).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

NAME = re.compile(r"^[\w][\w -]{0,39}$", re.UNICODE)
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


class People:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _dir(self, name: str) -> Path:
        if not NAME.match(name or ""):
            raise ValueError("name: letters, digits, spaces, '-' or '_', up to 40 characters")
        return self.root / name.strip().lower()

    def save(self, name: str, image: str | Path, note: str = "") -> dict:
        src = Path(image)
        if src.suffix.lower() not in IMAGE_EXT or not src.is_file():
            raise ValueError(f"reference must be an image file ({', '.join(sorted(IMAGE_EXT))})")
        d = self._dir(name)
        d.mkdir(exist_ok=True)
        n = len(list(d.glob("ref-*")))
        shutil.copy(src, d / f"ref-{n + 1}{src.suffix.lower()}")
        (d / "meta.json").write_text(json.dumps({"name": name, "note": note}, ensure_ascii=False), encoding="utf-8")
        return {"name": name, "references": n + 1}

    def refs(self, name: str) -> list[Path]:
        d = self._dir(name)
        if not d.is_dir():
            raise KeyError(f"no saved person {name!r}; known: {self.names()}")
        return sorted(d.glob("ref-*"))

    def names(self) -> list[str]:
        return sorted(json.loads((d / "meta.json").read_text(encoding="utf-8"))["name"]
                      for d in self.root.iterdir() if (d / "meta.json").exists())

    def delete(self, name: str) -> bool:
        d = self._dir(name)
        if d.is_dir():
            shutil.rmtree(d)
            return True
        return False
