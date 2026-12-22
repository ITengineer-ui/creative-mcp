"""What an assistant sees when it asks for a 25-second narrated video.

    python examples/demo_session.py                       # simulated ComfyUI, a beep instead of a voice
    SPEECH_URL=http://localhost:8000/v1 VOICE=ru_RU-denis-medium python examples/demo_session.py

ComfyUI is simulated (it returns ffmpeg test-pattern clips after a delay), so the demo
runs anywhere; the queue, tickets, clip stitching, last-frame continuation and narration
mixing are the real code paths.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from creativemcp.backends import Comfy, Speech
from creativemcp.jobs import JobManager
from creativemcp.people import People
from creativemcp.server import Studio


def make_media(d: Path) -> dict[str, bytes]:
    run = lambda *a: subprocess.run(["ffmpeg", "-v", "error", "-y", *a], check=True)  # noqa: E731
    run("-f", "lavfi", "-i", "testsrc2=s=320x180:d=1", "-frames:v", "1", str(d / "i.png"))
    run("-f", "lavfi", "-i", "testsrc2=s=320x180:r=24:d=2", "-pix_fmt", "yuv420p", str(d / "c.mp4"))
    run("-f", "lavfi", "-i", "sine=f=440:d=1", str(d / "b.mp3"))
    return {"png": (d / "i.png").read_bytes(), "mp4": (d / "c.mp4").read_bytes(), "mp3": (d / "b.mp3").read_bytes()}


class SimulatedComfy:
    def __init__(self, media, delay_s=1.5):
        self.media, self.delay, self.started, self.graphs = media, delay_s, {}, {}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        p = req.url.path
        if p == "/upload/image":
            return httpx.Response(200, json={"name": "upload.png"})
        if p == "/prompt":
            pid = f"p{len(self.graphs) + 1}"
            self.graphs[pid], self.started[pid] = json.loads(req.content)["prompt"], time.monotonic()
            return httpx.Response(200, json={"prompt_id": pid})
        if p.startswith("/history/"):
            pid = p.rsplit("/", 1)[1]
            if time.monotonic() - self.started[pid] < self.delay:
                return httpx.Response(200, json={})
            video = any(n["class_type"] == "SaveAnimatedWEBP" for n in self.graphs[pid].values())
            f = {"filename": f"{pid}.{'mp4' if video else 'png'}", "type": "output"}
            return httpx.Response(200, json={pid: {"status": {"status_str": "success"},
                                                   "outputs": {"9": {"videos" if video else "images": [f]}}}})
        if p == "/view":
            return httpx.Response(200, content=self.media["mp4" if req.url.params["filename"].endswith("mp4")
                                                         else "png"])
        return httpx.Response(404)


async def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    media = make_media(tmp)
    url = os.environ.get("SPEECH_URL")
    beep = httpx.MockTransport(lambda r: httpx.Response(200, content=media["mp3"]))
    speech = Speech(url, httpx.AsyncClient(timeout=120)) if url else Speech("http://beep/v1", httpx.AsyncClient(
        transport=beep))
    studio = Studio(Comfy("http://comfy", httpx.AsyncClient(transport=httpx.MockTransport(SimulatedComfy(media))),
                          poll_s=0.2), speech, People(tmp / "people"), tmp / "out", JobManager(default_wait_s=2),
                    voice=os.environ.get("VOICE", ""))
    narration = "Утро на ферме. Коза подходит к пруду и долго смотрит на воду. И вдруг решается."
    print('> generate_video(motion="a goat walks to a pond at sunrise", seconds=25,')
    print(f'                 narration="{narration}")')
    r = await studio.generate_video("a goat walks to a pond at sunrise", seconds=25, narration=narration, seed_=7)
    print(f"< {json.dumps(r, ensure_ascii=False)}")
    while r["status"] in ("queued", "running"):
        await asyncio.sleep(2)
        r = studio.jobs.status(r["job_id"])
        shown = {k: v for k, v in r.items() if k != "result"}
        print(f"> job_status({r['job_id']!r})\n< {json.dumps(shown, ensure_ascii=False)}")
    res = r["result"]
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration",
                              "-of", "json", res["video"]], capture_output=True, text=True).stdout
    info = json.loads(streams)
    print(f"  video: {Path(res['video']).name}  {res['clips']} clips stitched, "
          f"streams: {sorted({s['codec_type'] for s in info['streams']})}")
    for i, line in enumerate(res["narration"]):
        print(f"  clip {i + 1} narration: {line}")


if __name__ == "__main__":
    asyncio.run(main())
