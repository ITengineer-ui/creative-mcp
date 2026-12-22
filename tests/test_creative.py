import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest

from creativemcp import planning
from creativemcp.backends import BackendError, Comfy, Speech, fill, template
from creativemcp.jobs import JobManager
from creativemcp.people import People
from creativemcp.server import Studio, build

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


def ff(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    ff("-f", "lavfi", "-i", "testsrc2=s=256x144:d=1", "-frames:v", "1", str(d / "img.png"))
    ff("-f", "lavfi", "-i", "testsrc2=s=256x144:r=24:d=1", "-pix_fmt", "yuv420p", str(d / "clip.mp4"))
    ff("-f", "lavfi", "-i", "sine=f=300:d=1", str(d / "voice.mp3"))
    return {k: (d / f).read_bytes() for k, f in (("png", "img.png"), ("mp4", "clip.mp4"), ("mp3", "voice.mp3"))}


class FakeComfy:
    """ComfyUI's HTTP API in miniature: returns a PNG for image graphs and an MP4 for video graphs."""

    def __init__(self, media):
        self.media, self.prompts, self.uploads, self.n = media, [], [], 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/upload/image":
            self.uploads.append(request.content[:20])
            return httpx.Response(200, json={"name": f"upload{len(self.uploads)}.png"})
        if path == "/prompt":
            wf = json.loads(request.content)["prompt"]
            if any(n.get("class_type") == "BrokenNode" for n in wf.values()):
                return httpx.Response(400, text='{"error": "invalid prompt"}')
            self.n += 1
            self.prompts.append(wf)
            return httpx.Response(200, json={"prompt_id": f"p{self.n}"})
        if path.startswith("/history/"):
            pid = path.rsplit("/", 1)[1]
            wf = self.prompts[int(pid[1:]) - 1]
            video = any(n["class_type"] == "SaveAnimatedWEBP" for n in wf.values())
            f = {"filename": f"{pid}.{'mp4' if video else 'png'}", "subfolder": "", "type": "output"}
            return httpx.Response(200, json={pid: {"status": {"status_str": "success"},
                                                   "outputs": {"9": {"videos" if video else "images": [f]}}}})
        if path == "/view":
            return httpx.Response(200, content=self.media["mp4" if request.url.params["filename"].endswith(".mp4")
                                                         else "png"])
        return httpx.Response(404)


@pytest.fixture
def studio(media, tmp_path):
    fake = FakeComfy(media)
    spoken = []

    def speech(request):
        spoken.append(json.loads(request.content)["input"])
        return httpx.Response(200, content=media["mp3"])

    s = Studio(Comfy("http://comfy", httpx.AsyncClient(transport=httpx.MockTransport(fake)), poll_s=0),
               Speech("http://speech/v1", httpx.AsyncClient(transport=httpx.MockTransport(speech))),
               People(tmp_path / "people"), tmp_path / "out", JobManager(default_wait_s=30), voice="denis")
    s.fake, s.spoken = fake, spoken
    return s


# ------------------------------------------------------------------ planning
@pytest.mark.parametrize("seconds,parts", [(5, [5]), (10, [10]), (25, [10, 10, 5]), (21, [7, 7, 7]), (12.5, [10, 2.5])])
def test_chunks(seconds, parts):
    p = planning.chunks(seconds, min_last=2.5)
    assert p == parts and sum(p) == pytest.approx(seconds)


def test_narration_split_keeps_sentences_whole():
    text = "Утро на ферме. Козы выходят на луг. Солнце поднимается над прудом. Коза смотрит на воду. Она решается."
    lines = planning.split_narration(text, [10, 10, 5])
    assert " ".join(lines) == text and all(lines) and len(lines) == 3


def test_sizes_are_model_friendly():
    for aspect in planning.ASPECTS:
        w, h = planning.size(aspect, "draft")
        assert w % 64 == 0 and h % 64 == 0
    with pytest.raises(ValueError):
        planning.size("21:9")


def test_fill_and_templates():
    wf = fill({"a": {"inputs": {"seed": "{{SEED}}", "text": "a {{WHAT}} at dawn"}}}, {"SEED": 7, "WHAT": "goat"})
    assert wf["a"]["inputs"] == {"seed": 7, "text": "a goat at dawn"}
    with pytest.raises(BackendError, match="needs a value for CHECKPOINT"):
        fill(template("text2img"), {})
    assert not any(k.startswith("_") for k in template("img2vid"))


# ------------------------------------------------------------------ jobs
async def test_fast_job_returns_result_slow_job_returns_ticket():
    jm = JobManager(default_wait_s=0.05)

    async def quick():
        return {"file": "a.png"}

    async def slow():
        await asyncio.sleep(0.3)
        return {"file": "b.mp4"}

    assert (await jm.wait_or_ticket(jm.submit("quick", quick, 1)))["result"] == {"file": "a.png"}
    first = jm.submit("slow", slow, 60)
    second = jm.submit("slow 2", slow, 60)
    t1, t2 = await jm.wait_or_ticket(first), await jm.wait_or_ticket(second)
    assert t1["status"] == "running" and t2["status"] == "queued" and t2["eta_s"] > t1["eta_s"]
    await asyncio.sleep(0.7)
    assert jm.status(second.id)["status"] == "done"
    assert jm.status("job-9999")["status"] == "unknown"


async def test_failures_are_reported_not_raised():
    jm = JobManager(default_wait_s=1)

    async def boom():
        raise BackendError("ComfyUI rejected the workflow: missing node")

    r = await jm.wait_or_ticket(jm.submit("bad", boom, 1))
    assert r["status"] == "failed" and "missing node" in r["error"]


# ------------------------------------------------------------------ people
def test_people_library(tmp_path, media):
    img = tmp_path / "anna.png"
    img.write_bytes(media["png"])
    p = People(tmp_path / "lib")
    assert p.save("Anna", img)["references"] == 1 and p.save("Anna", img)["references"] == 2
    assert p.names() == ["Anna"] and len(p.refs("anna")) == 2
    with pytest.raises(ValueError):
        p.save("../etc", img)
    with pytest.raises(KeyError):
        p.refs("boris")
    assert p.delete("Anna") and p.names() == []


# ------------------------------------------------------------------ studio
async def test_image_with_person(studio, tmp_path, media):
    ref = tmp_path / "ref.png"
    ref.write_bytes(media["png"])
    studio.people.save("anna", ref)
    r = await studio.generate_image("portrait in a barn", "1:1", "draft", ["anna"], seed_=42)
    assert r["status"] == "done" and Path(r["result"]["file"]).exists() and r["result"]["seed"] == 42
    graph = studio.fake.prompts[-1]
    assert graph["3"]["inputs"]["seed"] == 42 and graph["5"]["inputs"]["width"] == 768   # draft 1:1
    assert "same person as reference: anna" in graph["6"]["inputs"]["text"]
    assert (await studio.generate_image("x", people=["nobody"]))["error"].startswith("\"no saved person")


async def test_long_video_with_narration(studio):
    text = "Утро на ферме. Козы выходят на луг. Солнце поднимается над прудом."
    r = await studio.generate_video("a goat walks to a pond", seconds=25, narration=text, seed_=1)
    res = r["result"]
    assert r["status"] == "done" and res["clips"] == 3 and res["seconds"] == 25
    img2vid = [p for p in studio.fake.prompts if "5" in p and p["5"]["class_type"] == "LTXVImgToVideo"]
    assert [p["5"]["inputs"]["length"] for p in img2vid] == [241, 241, 121]       # 8k+1 frames: 10 s -> 241, 5 s -> 121
    assert len(studio.fake.uploads) == 3      # key frame, then the last frame of each clip continues the take
    assert " ".join(studio.spoken) == text
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0",
                            res["video"]], capture_output=True, text=True, check=True).stdout.split()
    assert sorted(set(probe)) == ["audio", "video"]


async def test_video_validation(studio):
    assert "between 1 and 120" in (await studio.generate_video("x", seconds=500))["error"]
    long_text = " ".join(["слово"] * 40)
    assert "shorten the text" in (await studio.generate_video("x", seconds=5, narration=long_text))["error"]
    assert "not found" in (await studio.generate_video("x", image="/nope.png"))["error"]


def test_tools_registered(studio):
    tools = {t.name for t in asyncio.run(build(studio).list_tools())}
    assert tools == {"generate_image", "generate_video", "narrate", "job_status", "save_person", "list_people",
                     "delete_person"}
