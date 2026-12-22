[Русская версия](README.ru.md)

# creative-mcp — images, video and voice as tools for an AI assistant

An MCP server that lets an assistant (in a desktop app, an IDE or Open WebUI) **generate images,
narrated videos and speech** on your own GPU through ComfyUI and a local speech server. It is the
glue that makes generative models usable from a conversation: long jobs don't hang the chat, long
videos are built from short clips, the same person keeps the same face, and every error is a
sentence the assistant can act on.

![An assistant asks for a 25 s narrated video](docs/creative-mcp.gif)

*The demo session: a ticket with an ETA, polling, three clips stitched, narration split by sentences
and voiced by a real local voice. ComfyUI is simulated in the demo so it runs without a GPU.*

## Tools

| Tool | What it does |
|---|---|
| `generate_image(prompt, aspect, quality, people, seed)` | text-to-image; `aspect` 1:1 · 16:9 · 9:16 · 4:3 · 3:4, `quality` draft · normal · high |
| `generate_video(motion, seconds, image, narration, people, …)` | 1–120 s; from a text description or a start image, optional voice-over |
| `narrate(text, voice, speed)` | speech via any OpenAI-compatible `/v1/audio/speech` (e.g. [local-speech](https://github.com/ITengineer-ui/local-speech)) |
| `job_status(job_id)` | queued / running with ETA / done with files / failed with the reason |
| `save_person`, `list_people`, `delete_person` | a library of reference photos so people stay consistent across images and shots |

## What makes it work in practice

**Tickets instead of hanging calls.** Every generation waits up to `WAIT_S` seconds (default 20).
Done by then → the files come back. Otherwise the assistant gets
`{"job_id", "status": "running", "eta_s", "hint"}` and polls `job_status`. ETAs include the work
queued ahead, and jobs run one at a time on the GPU (`GPU_SLOTS`) in order.

**Long takes from short clips.** Video models render ~10 s at a time. A 25 s request becomes clips
of 10 + 10 + 5 s (a uselessly short tail is rebalanced: 21 s → 7 + 7 + 7); **each clip starts from
the last frame of the previous one**, so the take continues instead of cutting; frame counts are
rounded to the `8k+1` the models expect; ffmpeg stitches the result.

**Narration that fits.** The voice-over is split across clips by whole sentences, proportionally to
clip length, voiced line by line and placed at the start of its clip. Text that can't fit the
requested duration (~2.5 words/s) is rejected up front with the numbers, before any GPU time is spent.

**Validation before the queue.** Unknown aspect, a person who was never saved, a missing start
image, an out-of-range duration — all answered immediately in plain words.

## Your models

Workflows are ComfyUI API-format JSON in `creativemcp/workflows/` with `{{PLACEHOLDERS}}`
(`PROMPT`, `WIDTH`, `HEIGHT`, `SEED`, `STEPS`, `IMAGE`, `FRAMES`, `MOTION`, `REFS`…). The shipped
ones are examples (SDXL-style image, LTX-Video image-to-video); export your own graph with
"Save (API format)", put the placeholders in, and the tools don't change.

## Run

```bash
pip install -e .
COMFY_URL=http://127.0.0.1:8188 SPEECH_URL=http://127.0.0.1:8000/v1 VOICE=ru_RU-denis-medium creative-mcp
```

Any MCP client (desktop assistants, IDE plugins):

```json
{"mcpServers": {"creative": {"command": "creative-mcp", "env": {"COMFY_URL": "http://127.0.0.1:8188"}}}}
```

Open WebUI via [mcpo](https://github.com/open-webui/mcpo): `mcpo --port 8011 -- creative-mcp`.

## Tests

```bash
pip install -e ".[dev]" && pytest -q     # 15 tests; needs ffmpeg
```

A fake ComfyUI that returns real PNG/MP4 files: clip planning and rebalancing, narration split,
image sizes, template filling, tickets vs immediate results, queue ETAs, failures surfaced as
messages, the people library (including path-traversal names), an image with a saved person, a
25 s narrated video end to end (three clips, 8k+1 frames, last-frame continuation, audio + video
streams in the output), input validation, and MCP tool registration.

## Docker

Multi-arch images (amd64 + arm64) are built by GitHub Actions on every `v*` tag and published to GitHub Container Registry:

```bash
docker run -i --rm -v $PWD/out:/out -e COMFY_URL=http://host.docker.internal:8188 -e SPEECH_URL=http://host.docker.internal:8000/v1 ghcr.io/itengineer-ui/creative-mcp
```

Runs the MCP server on stdio (`-i`) with ffmpeg; results land in `./out`. The process runs as a non-root user.

## License

MIT
