"""MCP server: images, video and voice for any MCP-capable assistant.

    creative-mcp            # stdio; configure with env vars (see README)

Every generation tool waits up to ``wait_s`` seconds; if the job isn't done by
then it returns a ticket and the assistant polls ``job_status``. Errors come back
as plain sentences the model can act on, never as stack traces.
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from . import planning
from .backends import BackendError, Comfy, Speech, fill, seed, template
from .jobs import JobManager
from .people import People


class Studio:
    def __init__(self, comfy: Comfy, speech: Speech, people: People, out_dir: Path, jobs: JobManager | None = None,
                 checkpoint: str = "sdxl.safetensors", video_checkpoint: str = "ltx-video.safetensors",
                 voice: str = "", fps: int = 24):
        self.comfy, self.speech, self.people, self.out = comfy, speech, people, Path(out_dir)
        self.jobs = jobs or JobManager()
        self.checkpoint, self.video_checkpoint, self.voice, self.fps = checkpoint, video_checkpoint, voice, fps

    # ------------------------------------------------------------------ work units
    async def _image(self, prompt: str, aspect: str, quality: str, people: list[str], s: int, prefix: str) -> Path:
        w, h = planning.size(aspect, quality)
        refs = [await self.comfy.upload(p) for name in people for p in self.people.refs(name)[:1]]
        text = prompt + (f", same person as reference: {', '.join(people)}" if people else "")
        wf = fill(template("text2img"), {"CHECKPOINT": self.checkpoint, "WIDTH": w, "HEIGHT": h, "PROMPT": text,
                                         "NEGATIVE": "blurry, distorted face, extra fingers, watermark, text",
                                         "SEED": s, "STEPS": planning.QUALITY[quality]["steps"], "PREFIX": prefix,
                                         "REFS": ",".join(refs)})
        [first, *_] = await self.comfy.run(wf, self.out)
        return first

    async def _clip(self, image: Path, motion: str, seconds: float, aspect: str, quality: str, s: int,
                    prefix: str) -> Path:
        w, h = planning.size(aspect, "draft" if quality == "draft" else "normal")
        name = await self.comfy.upload(image)
        frames = int(seconds * self.fps) // 8 * 8 + 1      # video models want 8k+1 frames
        wf = fill(template("img2vid"), {"VIDEO_CHECKPOINT": self.video_checkpoint, "IMAGE": name, "MOTION": motion,
                                        "NEGATIVE": "jitter, morphing, flicker, text", "WIDTH": w, "HEIGHT": h,
                                        "FRAMES": frames, "SEED": s, "STEPS": planning.QUALITY[quality]["steps"],
                                        "PREFIX": prefix})
        [clip, *_] = await self.comfy.run(wf, self.out)
        return clip

    async def _video(self, motion: str, seconds: float, aspect: str, quality: str, image: str | None,
                     narration: str, people: list[str], s: int) -> dict:
        parts = planning.chunks(seconds)
        lines = planning.split_narration(narration, parts) if narration else [""] * len(parts)
        key = Path(image) if image else await self._image(motion, aspect, quality, people, s, "key")
        clips = []
        for i, (sec, _line) in enumerate(zip(parts, lines, strict=True)):
            clips.append(await self._clip(key, motion, sec, aspect, quality, s + i, f"clip{i}"))
            key = last_frame(clips[-1], self.out / f"last{i}.png")    # next clip continues from here
        film = concat(clips, self.out / f"video-{s}.mp4")
        voiced = []
        if narration:
            for i, line in enumerate(lines):
                if line:
                    voiced.append(await self.speech.narrate(line, self.voice, self.out / f"line{i}.mp3"))
            film = mux(film, voiced, parts, self.out / f"video-{s}-voiced.mp4")
        return {"video": str(film), "clips": len(clips), "seconds": round(sum(parts), 2), "narration": lines}

    # ------------------------------------------------------------------ tool bodies
    async def generate_image(self, prompt: str, aspect: str = "16:9", quality: str = "normal",
                             people: list[str] | None = None, seed_: int | None = None, wait_s: float | None = None):
        try:
            planning.size(aspect, quality)
            for p in people or []:
                self.people.refs(p)
        except (ValueError, KeyError) as e:
            return {"error": str(e)}
        s = seed(seed_)
        job = self.jobs.submit(f"image: {prompt[:40]}", lambda: self._as_dict(
            self._image(prompt, aspect, quality, people or [], s, f"img-{s}"), seed=s),
            planning.estimate("image", quality=quality, people=len(people or [])))
        return await self.jobs.wait_or_ticket(job, wait_s)

    async def generate_video(self, motion: str, seconds: float = 5, aspect: str = "16:9", quality: str = "normal",
                             image: str | None = None, narration: str = "", people: list[str] | None = None,
                             seed_: int | None = None, wait_s: float | None = None):
        if not 1 <= seconds <= 120:
            return {"error": "seconds must be between 1 and 120"}
        if narration and planning.speech_seconds(narration) > seconds * 1.1:
            return {"error": f"narration needs ~{planning.speech_seconds(narration)} s but the video is {seconds} s; "
                             "shorten the text or make the video longer"}
        if image and not Path(image).is_file():
            return {"error": f"image not found: {image}"}
        s = seed(seed_)
        job = self.jobs.submit(f"video {seconds}s: {motion[:40]}", lambda: self._video(
            motion, seconds, aspect, quality, image, narration, people or [], s),
            planning.estimate("video", seconds, quality, len(people or [])))
        return await self.jobs.wait_or_ticket(job, wait_s)

    @staticmethod
    async def _as_dict(coro, **extra):
        return {"file": str(await coro), **extra}


# ------------------------------------------------------------------ ffmpeg helpers
def _ff(*args: str) -> None:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-y", *args], capture_output=True,
                       text=True, check=False)
    if p.returncode:
        raise BackendError(p.stderr.strip().splitlines()[-1] if p.stderr else "ffmpeg failed")


def last_frame(video: Path, out: Path) -> Path:
    _ff("-sseof", "-0.1", "-i", str(video), "-frames:v", "1", "-update", "1", str(out))
    return out


def concat(clips: list[Path], out: Path) -> Path:
    if len(clips) == 1 and clips[0].suffix == ".mp4":
        return clips[0]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.writelines(f"file '{c.resolve()}'\n" for c in clips)
    _ff("-f", "concat", "-safe", "0", "-i", f.name, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out))
    return out


def mux(video: Path, lines: list[Path], parts: list[float], out: Path) -> Path:
    """Place each narration line at the start of its clip, mix, attach to the video."""
    args, labels, t = ["-i", str(video)], [], 0.0
    starts = []
    for p in parts:
        starts.append(t)
        t += p
    for i, (line, start) in enumerate(zip(lines, starts, strict=False)):
        args += ["-i", str(line)]
        ms = int(start * 1000)
        labels.append(f"[{i + 1}:a]adelay={ms}|{ms}[a{i}]")
    graph = ";".join(labels) + ";" + "".join(f"[a{i}]" for i in range(len(lines))) + \
        f"amix=inputs={len(lines)}:normalize=0[aout]"
    _ff(*args, "-filter_complex", graph, "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac",
        "-shortest", str(out))
    return out


# ------------------------------------------------------------------ MCP wiring
def build(studio: Studio) -> FastMCP:
    mcp = FastMCP("creative")

    @mcp.tool()
    async def generate_image(prompt: str, aspect: str = "16:9", quality: str = "normal",
                             people: list[str] | None = None, seed: int | None = None) -> dict:
        """Generate an image. aspect: 1:1, 16:9, 9:16, 4:3, 3:4. quality: draft, normal, high.
        people: names saved with save_person, to keep the same face. Returns the file or a ticket."""
        return await studio.generate_image(prompt, aspect, quality, people, seed)

    @mcp.tool()
    async def generate_video(motion: str, seconds: float = 5, aspect: str = "16:9", quality: str = "normal",
                             image: str | None = None, narration: str = "", people: list[str] | None = None,
                             seed: int | None = None) -> dict:
        """Generate a video of 1-120 s: describe the motion; optionally start from an image file. Long takes are
        rendered as <=10 s clips that continue from each other's last frame. narration is spoken over the video
        (about 2.5 words per second). Usually returns a ticket - poll job_status."""
        return await studio.generate_video(motion, seconds, aspect, quality, image, narration, people, seed)

    @mcp.tool()
    async def narrate(text: str, voice: str = "", speed: float = 1.0) -> dict:
        """Speak text with a local voice; returns an mp3 file. Numbers and dates are read correctly in Russian."""
        try:
            out = await studio.speech.narrate(text, voice or studio.voice, studio.out / f"speech-{seed(None)}.mp3",
                                              speed)
            return {"file": str(out), "seconds": planning.speech_seconds(text)}
        except BackendError as e:
            return {"error": str(e)}

    @mcp.tool()
    async def job_status(job_id: str) -> dict:
        """Status of a generation started earlier: queued/running with ETA, done with the result, or failed."""
        return studio.jobs.status(job_id)

    @mcp.tool()
    async def save_person(name: str, image: str, note: str = "") -> dict:
        """Remember a person's face from an image file so later images/videos can keep it (people=[name])."""
        try:
            return studio.people.save(name, image, note)
        except ValueError as e:
            return {"error": str(e)}

    @mcp.tool()
    async def list_people() -> dict:
        """Names of saved people."""
        return {"people": studio.people.names()}

    @mcp.tool()
    async def delete_person(name: str) -> dict:
        """Forget a saved person."""
        return {"deleted": studio.people.delete(name)}

    return mcp


def main() -> None:
    env = os.environ
    out = Path(env.get("CREATIVE_OUT", "out"))
    studio = Studio(Comfy(env.get("COMFY_URL", "http://127.0.0.1:8188")),
                    Speech(env.get("SPEECH_URL", "http://127.0.0.1:8000/v1")),
                    People(env.get("PEOPLE_DIR", "people")), out,
                    JobManager(int(env.get("GPU_SLOTS", "1")), float(env.get("WAIT_S", "20"))),
                    env.get("CHECKPOINT", "sdxl.safetensors"), env.get("VIDEO_CHECKPOINT", "ltx-video.safetensors"),
                    env.get("VOICE", ""))
    build(studio).run()


if __name__ == "__main__":
    main()
