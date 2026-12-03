# Meeting Canvas

Real-time AI meeting visualization. Speak into your mic — AI agents listen, extract, and organize your conversation into a live visual whiteboard with zones, hierarchy, connections, and notes.

![Meeting Canvas](https://img.shields.io/badge/Python-3.10+-blue) ![License](https://img.shields.io/badge/license-MIT-green)

![The built-in demo: a board drawing itself during a supply planning meeting](docs/demo.gif)

*The built-in demo, a scripted meeting. It plays with no API keys.*

## See it in 30 seconds, no keys needed

Download `frontend.html` and open it in Chrome or Edge. Opened as a plain file it plays the built-in demo by itself. Once the app is running, **Watch the demo** does the same.

## What It Does

- **Live transcription** via Deepgram Nova-3, with speakers told apart and words shown while they are spoken
- **Multi-agent extraction** — 3-6 AI agents dynamically scale based on conversation complexity
- **A board that draws itself** — topics become zones, processes become numbered steps, and new items are inked in and highlighted as they land
- **A camera** — the board keeps itself in view as it grows; drag to pan, scroll to zoom
- **Replay** — scrub the timeline back to any moment, or replay the whole meeting in about 25 seconds
- **Click to source** — click an item to see the transcript lines it came from and who said them; click a line to see what it put on the board
- **Save and open sessions** — keep a meeting as a file and reopen it later
- **Executive summary** — one-click Sonnet-powered meeting summary
- **Export** — download as `.drawio` file (works in Lucidchart, Draw.io, etc.)

### On the board

| Do this | To |
|---------|----|
| Drag the background, scroll | Pan and zoom |
| Double-click the background, or press `0` | Fit the whole board |
| Press `F` | Hide the side panels (good for sharing your screen) |
| Press `Space` | Replay or pause |
| Hover an item | See its detail, speakers and time |
| Click an item or a transcript line | Trace it to its source |

## Quick Start (2 minutes)

### 1. Get API Keys

| Service | Free Tier | Link |
|---------|-----------|------|
| **Deepgram** | $200 free credit | [console.deepgram.com](https://console.deepgram.com) |
| **Anthropic** | Pay-as-you-go (see [Cost](#cost)) | [console.anthropic.com](https://console.anthropic.com) |

### 2. Install

Needs Python 3.10 or newer.

```bash
git clone https://github.com/DDeWaide/meeting-canvas.git
cd meeting-canvas
python -m pip install -r requirements.txt
```

No git? Use the green **Code** button on GitHub, choose **Download ZIP**, unzip it, and open a terminal in that folder.

### 3. Run

```bash
# Option A: Just run it and enter your keys in the browser (easiest)
python -m uvicorn app:app --reload

# Option B: Set your keys first, so the browser never asks
# Mac/Linux:
export DEEPGRAM_API_KEY="your-key"
export ANTHROPIC_API_KEY="your-key"

# Windows PowerShell:
$env:DEEPGRAM_API_KEY="your-key"
$env:ANTHROPIC_API_KEY="your-key"

python -m uvicorn app:app --reload
```

### 4. Open

Go to **http://localhost:8000** in Chrome or Edge → enter API keys if prompted → click **Start Recording** → talk.

If something goes wrong (a rejected key, no microphone), the reason shows in the status pill at the top of the page.

## Configuration

All optional. Set these as environment variables before starting the server.

| Variable | Default | What it does |
|----------|---------|--------------|
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Model the agents use to build the whiteboard |
| `SUMMARY_MODEL` | `claude-sonnet-5-5` | Model for the Summary button |
| `MIN_AGENTS` / `MAX_AGENTS` | `3` / `6` | Size of the agent pool |
| `DISPATCH_EVERY_N` | `2` | Utterances to collect before an agent runs |
| `MAX_DISPATCH_GAP` | `15` | Longest wait in seconds before an agent runs anyway |
| `PRICE_IN_PER_MTOK` / `PRICE_OUT_PER_MTOK` | from `LLM_MODEL` | Prices the cost meter uses, in USD per million tokens |
| `DG_INTERIM` | `1` | Show words while they are being spoken. Set to `0` to show finished lines only |

## Hosted Deployment

If you want to host this for others (they bring their own API keys):

> **One meeting per server, for now.** The server keeps a single session, and Summary and Export act on the most recent one. Run a separate instance for each person or team; do not put one shared public instance in front of several users yet.

### Docker

```bash
docker build -t meeting-canvas .
docker run -p 8000:8000 meeting-canvas
```

### Railway / Render / Fly.io

1. Push `app.py`, `frontend.html`, `requirements.txt`, and `Dockerfile` to a repo
2. Connect to your preferred platform
3. Deploy — no env vars needed (users enter their own keys)

### HTTPS Required

Browsers require HTTPS for microphone access on non-localhost domains. Make sure your deployment has SSL (most platforms handle this automatically).

## How It Works

```
Mic Audio → Deepgram (transcription) → Agent Pool → Claude Haiku (extraction) → Visual Canvas
                                           ↕
                                    Dynamic scaling (3-6 agents)
                                    Content classification
                                    Specialization shifting
```

**Capacitor Architecture:** Agents have specializations (structural, notes, relationships, ambiguity) and dynamically scale up when conversation gets complex, scale down during quiet periods. A merge layer deduplicates across agents.

## Cost

Roughly **$0.04-0.08 per minute** of meeting for extraction on the default model (Claude Haiku 4.5). The meter in the left panel shows the running extraction cost for your session. Each Summary is a separate Claude Sonnet call, a few cents for a typical meeting. Deepgram has a generous free tier.

## Files

```
app.py           — FastAPI backend, agent pool, Deepgram/Anthropic integration
frontend.html    — Single-file frontend (no build step)
requirements.txt — Python dependencies
Dockerfile       — Container deployment
```

## License

MIT — use it, modify it, ship it.
