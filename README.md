# Meeting Canvas

Real-time AI meeting visualization. Speak into your mic — AI agents listen and turn the conversation into a live whiteboard, a running record of decisions and actions, and a recap you can send the moment the meeting ends. Everything it writes down links back to the words it came from.

![Meeting Canvas](https://img.shields.io/badge/Python-3.10+-blue) ![License](https://img.shields.io/badge/license-MIT-green)

![The built-in demo: a board and a record building themselves during a supply planning meeting, then the recap](docs/demo.gif)

*The built-in demo, a scripted meeting. It plays with no API keys.*

## See it in 30 seconds, no keys needed

Download `frontend.html` and open it in Chrome or Edge. Opened as a plain file it plays the built-in demo by itself. Once the app is running, **Demo** does the same.

## What It Does

- **Live transcription** via ElevenLabs Scribe v3 Live or Deepgram Nova-3, with speakers told apart and words shown while they are spoken. Click a speaker's name in the transcript to name them; with ElevenLabs, people who are addressed by name can get their name automatically
- **Several agents on every stretch of talk** — one builds the board, one keeps the record, and a third draws the arrows when someone mentions a dependency. Three agents stay awake and up to six wake up when all of them are busy
- **A board that draws itself** — topics become zones, processes become numbered steps, and new items are inked in and highlighted as they land
- **The record** — decisions, actions with an owner and a date, risks, open questions and key numbers, kept the way a project manager keeps a RAID log. When an action gets its owner two minutes later, the entry is updated instead of duplicated
- **Before you wrap up** — a running check for actions with no owner, actions with no date and questions still open
- **Citations** — every record entry and every sentence of the recap shows the time it was said. Click it to jump to that line of the transcript
- **Recap** — a subject line and a bottom-line summary written by Claude Sonnet, then decisions, an actions table (who, what, by when), risks, open questions and numbers. Copy it for email, copy a short version for chat, copy the board as a picture, or download one page that holds the recap, the board exactly as it was drawn and the whole transcript the citations point into
- **Listen** — the recap read aloud while the board builds itself again. Each sentence brings in the part of the board it is about, lights it up, and shows as a caption; the transcript and the record follow along. It stays short: about a quarter of the meeting's length, three minutes at most for a meeting of up to half an hour, and never more than five. The voice is ElevenLabs when you use an ElevenLabs key, otherwise your browser's own
- **A camera** — the board keeps itself in view as it grows; drag to pan, scroll to zoom
- **Replay** — scrub the timeline back to any moment, or replay the whole meeting in about 25 seconds. The record rewinds with the board
- **Save and open sessions** — keep a meeting as a file and reopen it later, recap included
- **Export** — download the board as a `.drawio` file (works in Lucidchart, Draw.io, etc.)

<img src="docs/recap.png" alt="The recap for the demo meeting: a summary with its sources, decisions, an actions table, risks, open questions, numbers, and the board" width="560">

![Listen: the recap as captions while the demo board builds itself again, one part per sentence](docs/listen.gif)

*Listen, shown here without sound: the caption is the sentence being spoken.*

### On the board

| Do this | To |
|---------|----|
| Drag the background, scroll | Pan and zoom |
| Double-click the background, or press `0` | Fit the whole board |
| Press `F` | Hide the side panels (good for sharing your screen) |
| Press `Space` | Replay or pause. While Listen is playing: pause or resume it, and `Esc` stops it |
| Hover an item | See its detail, speakers and time |
| Click an item, a record entry or a transcript line | Trace it to its source, in either direction |
| Click a time chip in the record or the recap | Jump to that line of the transcript |
| Click a speaker's name in the transcript | Name that speaker everywhere |

## Quick Start (2 minutes)

### 1. Get API Keys

You need the Anthropic key and **one** of the two transcript keys. With both, ElevenLabs does the transcribing and Deepgram takes over if it cannot start.

| Service | Used for | Cost | Link |
|---------|----------|------|------|
| **Anthropic** | The agents and the recap | Pay-as-you-go (see [Cost](#cost)) | [console.anthropic.com](https://console.anthropic.com) |
| **ElevenLabs** | Live transcript with Scribe v3 Live, and the voice for Listen | $0.22 per hour of audio | [elevenlabs.io/app/settings/api-keys](https://elevenlabs.io/app/settings/api-keys) |
| **Deepgram** | Live transcript with Nova-3 | $200 free credit | [console.deepgram.com](https://console.deepgram.com) |

If you limit what your ElevenLabs key may do, give it Speech to Text, plus Text to Speech if you want Listen in the ElevenLabs voice.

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
export ANTHROPIC_API_KEY="your-key"
export ELEVENLABS_API_KEY="your-key"     # and/or DEEPGRAM_API_KEY

# Windows PowerShell:
$env:ANTHROPIC_API_KEY="your-key"
$env:ELEVENLABS_API_KEY="your-key"       # and/or $env:DEEPGRAM_API_KEY

python -m uvicorn app:app --reload
```

### 4. Open

Go to **http://localhost:8000** in Chrome or Edge → enter API keys if prompted → click **Start recording** → talk. When you are done, click **Stop**, then **Recap**.

The line under **Transcript** says which service is transcribing. If something goes wrong, the reason shows at the top of the page:

| You see | What to do |
|---------|------------|
| `Transcription could not start. ElevenLabs ...` and the key popup again | The transcript key was refused. Check it, or use the other service. The popup keeps what you typed |
| `Anthropic refused the API key` | Check the Anthropic key. **Keys** reopens the popup at any time |
| `... stopped (...). Now transcribing with Deepgram Nova-3.` | ElevenLabs could not start and Deepgram took over. The meeting carries on |
| `Agent problem, ... not added to the board` | One agent's call failed twice. The other agents keep going, and the Agents panel counts the failures |
| `This browser only allows the microphone on https or on localhost` | Open it as `http://localhost:8000`, or put it behind HTTPS |

## Configuration

All optional. Set these as environment variables before starting the server.

| Variable | Default | What it does |
|----------|---------|--------------|
| `STT_PROVIDER` | `auto` | `auto` transcribes with ElevenLabs when it has a key and falls back to Deepgram. `elevenlabs` or `deepgram` uses only that one |
| `STT_LANGUAGE` | `en` | Language ElevenLabs should expect, as an ISO code. Leave it empty to let it detect. Deepgram is set to English |
| `ELEVENLABS_STT_MODEL` | `scribe_v3_live` | ElevenLabs transcription model |
| `LLM_MODEL` | `claude-haiku-4-5-20251001` | Model the agents use for the board and the record |
| `SUMMARY_MODEL` | `claude-sonnet-5-5` | Model that writes the recap's subject line and summary |
| `FANOUT` | `1` | `1` gives each stretch of talk to separate board, record and arrow agents. `0` uses one all-round agent per stretch, which costs less |
| `MIN_AGENTS` / `MAX_AGENTS` | `3` / `6` | Size of the agent pool |
| `DISPATCH_EVERY_N` | `2` | Transcript lines to collect before the agents run |
| `MAX_DISPATCH_GAP` | `15` | Longest wait in seconds before the agents run anyway |
| `PRICE_IN_PER_MTOK` / `PRICE_OUT_PER_MTOK` | from `LLM_MODEL` | Prices the cost meter uses, in USD per million tokens |
| `DG_INTERIM` | `1` | With Deepgram, show words while they are being spoken. Set to `0` to show finished lines only |
| `ELEVENLABS_MODEL` / `ELEVENLABS_VOICE_ID` | `eleven_v4` / George | Voice model and voice that Listen uses |

## Hosted Deployment

If you want to host this for others (they bring their own API keys):

> **Small server, no accounts.** Each recording gets its own id, and Recap, Export and Listen only work with that id, so several people can record on one server at the same time. Meetings live in memory only: at most 40 at once, each kept for 6 hours after it was last used, and all of them are gone when the server restarts. There are no logins and no rate limits, so treat a public instance as a demo.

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
Mic audio → ElevenLabs Scribe v3 Live or Deepgram Nova-3 → numbered transcript lines, with speakers
                              │  every couple of lines
              ┌───────────────┼────────────────┐
        board agent      record agent      arrow agent (after the board agent,
              │               │             when a dependency was mentioned)
   zones, groups, steps   decisions, actions,     │
        and items         risks, questions,   connectors
              │               numbers             │
              └───────────────┼────────────────┘
                      merge, with sources → live board + record
                              │  when you press Recap
                   Claude Sonnet → subject line and summary, each sentence with its sources
                              │  when you press Listen
                   ElevenLabs voice → audio, with the moment each sentence starts,
                   so the board can build itself again in step with it
```

**Capacitor architecture.** Agents are not fixed specialists. Each stretch of talk becomes two or three jobs (board, record, arrows), and any free agent takes the next job. Three agents stay awake; when all are busy more wake up, to a maximum of six, and they go back to sleep when it has been quiet for a while. A failed call is retried once, and one agent failing does not stop the others.

**Sources.** Transcript lines are numbered. Every agent has to say which lines support what it adds, the server throws out line numbers that do not exist, and the page turns the rest into the time chips you click.

**The record** follows how project managers keep a RAID log: actions with an owner and a due date, risks, issues and decisions. The recap follows the usual advice for follow-up emails: bottom line first, then each action as who, what and by when.

## Cost

**Agents:** expect a few cents per minute of meeting on the default model (Claude Haiku 4.5). The board agent reads every stretch of talk and the record agent reads most of them, so this is about one and a half times what the board alone would cost; `FANOUT=0` goes back to one call per stretch. The meter in the left panel shows the running cost for your session.

**Recap:** one Claude Sonnet call each time you open it after something new was said, a few cents for a typical meeting.

**Transcript:** ElevenLabs lists Scribe v3 Live at $0.22 per hour of audio. Deepgram gives new accounts $200 of credit.

**Listen:** with an ElevenLabs key, the first time you play a recap its text (a few hundred to a few thousand characters) is charged to your ElevenLabs credits; playing the same recap again costs nothing. The browser's voice is free.

## Files

```
app.py           — FastAPI backend: transcription, agent pool, record, recap, export
frontend.html    — Single-file frontend (no build step)
requirements.txt — Python dependencies
Dockerfile       — Container deployment
docs/            — Pictures for this page
```

## License

MIT — use it, modify it, ship it.
