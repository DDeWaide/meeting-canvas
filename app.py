"""
Meeting Canvas v7 - a live meeting board kept by a small team of agents

Speech is transcribed live by ElevenLabs Scribe v3 Live (or Deepgram Nova-3). Each
stretch of talk then goes to several agents at once:
one builds the board, one keeps the record (decisions, actions, risks, questions,
numbers) and one draws connectors when a relationship is described. A recap ready
to send is written from that record, with every line traceable to the transcript.

Run: python -m uvicorn app:app --reload
Open: http://localhost:8000
"""

import os, re, json, asyncio, time, secrets, base64, urllib.request, urllib.error, urllib.parse
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from anthropic import Anthropic
import websockets

# -- Config --------------------------------------------------
DEEPGRAM_API_KEY = os.environ.get("DEEPGRAM_API_KEY", "")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "")     # live transcription, and reads the recap aloud
# Which engine transcribes: "elevenlabs", "deepgram", or "auto" (ElevenLabs when it has a key, Deepgram otherwise or as fallback)
STT_PROVIDER = os.environ.get("STT_PROVIDER", "auto").lower()
STT_LANGUAGE = os.environ.get("STT_LANGUAGE", "en")               # ElevenLabs only; empty lets it detect the language
ELEVENLABS_STT_MODEL = os.environ.get("ELEVENLABS_STT_MODEL", "scribe_v3_live")
LLM_MODEL = os.environ.get("LLM_MODEL", "claude-haiku-4-5-20251001")
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "claude-sonnet-5-5")           # writes the recap
ELEVENLABS_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_v4")
ELEVENLABS_VOICE_ID = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")   # "George", a stock voice every account has
MIN_AGENTS = int(os.environ.get("MIN_AGENTS", "3"))
MAX_AGENTS = int(os.environ.get("MAX_AGENTS", "6"))
DISPATCH_EVERY_N = int(os.environ.get("DISPATCH_EVERY_N", "2"))   # utterances
MAX_DISPATCH_GAP = int(os.environ.get("MAX_DISPATCH_GAP", "15"))  # seconds
DG_INTERIM = os.environ.get("DG_INTERIM", "1") != "0"             # show words on screen while they are being spoken
FANOUT = os.environ.get("FANOUT", "1") != "0"                     # several agents per stretch of talk, each with one job
# Newer models think before answering and that thinking counts against max_tokens,
# so both limits leave room for it.
EXTRACT_MAX_TOKENS = int(os.environ.get("EXTRACT_MAX_TOKENS", "4000"))
SUMMARY_MAX_TOKENS = int(os.environ.get("SUMMARY_MAX_TOKENS", "8000"))
SESSION_TTL = 6 * 3600   # seconds a finished meeting stays available for recap and export

# Extraction price in USD per million tokens (input, output), used by the on-screen cost meter.
# Matched on the start of LLM_MODEL. Override with PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK.
MODEL_PRICES = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-5-5": (0.10, 0.50),    # prompts up to 100K tokens
    "claude-sonnet-5-5": (2.00, 10.00),
}

def _extraction_price():
    price = next((p for name, p in MODEL_PRICES.items() if LLM_MODEL.startswith(name)), None)
    if price is None:
        price = MODEL_PRICES["claude-haiku-4-5"]
        print(f"No price on file for {LLM_MODEL}; the cost meter assumes ${price[0]}/${price[1]} per million tokens. "
              "Set PRICE_IN_PER_MTOK and PRICE_OUT_PER_MTOK to correct it.")
    return (float(os.environ.get("PRICE_IN_PER_MTOK", price[0])),
            float(os.environ.get("PRICE_OUT_PER_MTOK", price[1])))

PRICE_IN, PRICE_OUT = _extraction_price()

app = FastAPI(title="Meeting Canvas v7")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def get_frontend():
    with open("frontend.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


# -- Prompts -------------------------------------------------
# Only names that frontend.html has a drawing for (its ICONS table). Anything else shows as a grey box.
ICON_TYPES = """VISUAL TYPES: warehouse, factory, office, store, hospital, house, truck, car, plane, train, ship, person, team, doctor, chef, worker, audience, database, cloud, server, laptop, phone, code, robot, document, book, folder, email, money, chart, target, trophy, handshake, briefcase, calendar, plate, cup, bottle, pot, ingredient, cake, pizza, apple, tree, mountain, sun, water, leaf, fire, globe, animal, key, lock, camera, music, gift, flag, bell, clock, lightbulb, compass, toolbox, package, shield, heart, star, warning, beaker, atom, dna, pill, idea, question, checkmark, loop, connection, growth, decline, generic"""

BASE_PROMPT = f"""You are a real-time meeting whiteboard assistant. You maintain a LIVING whiteboard.

RULES:
1. CREATE SEPARATE ZONES for each distinct topic, option, workstream, or decision area. Meetings typically have 3-8 zones.
2. REUSE EXISTING ZONES when new content belongs to the same topic. Check the CURRENT WHITEBOARD carefully - add items to existing zones and groups before creating new ones. Only create a new zone when the topic is genuinely distinct.
3. Only add NEW items not already on the whiteboard. Check existing labels carefully.
4. Use "modifications" to update existing items when information changes, not duplicates.
5. CONNECTORS only for explicit cross-zone relationships. Max 3-4 total.
6. Items support hierarchy: "group" (container), "step" (ordered/numbered), "item" (standalone).

HIERARCHY & STRUCTURE:
- When someone describes a PROCESS, WORKFLOW, or SEQUENCE, use a "group" container with "step" children. Number steps via the "order" field (1, 2, 3...). Steps should be concise action phrases.
- When someone lists COMPONENTS, OPTIONS, or CATEGORIES, use a "group" container with "item" children.
- Use "parent" to nest items inside groups. This creates visual hierarchy on the whiteboard.
- Standalone items (no parent) should only be used for one-off facts or entities that don't belong in a group.

DETAIL FIELD:
- Every item MUST have a useful "detail" field - a short plain-English explanation of what this item means in context. Examples: "Chicago warehouse has 40% excess stock", "Sarah owns this by Friday", "Estimated 3-week lead time". This shows on hover.
- Details should give someone who just joined the meeting enough context to understand the item.

ZONE GUIDANCE:
- Each major topic, option, lever, or workstream deserves its own zone
- If a zone has more than 10-12 items, it probably needs to be split
- Use descriptive zone names that capture the specific subtopic

SOURCES:
- Every transcript line starts with its line number and speaker, like [L12 | Speaker 2]. Give each new item a "src" list holding the line numbers it came from.

{ICON_TYPES}

OUTPUT - ONLY valid JSON, no fencing:
{{
  "zones": [{{"id":"zone_id","name":"Zone Name","color":"amber|blue|green|purple|red|cyan|pink|teal"}}],
  "items_add": [{{"id":"item_id","label":"Label","visual":"type","zone":"zone_id","detail":"Plain English context explanation","parent":"optional_parent_id","item_type":"group|step|item","order":1,"src":[12]}}],
  "items_remove": [],
  "modifications": [{{"id":"item_id","field":"label|visual|detail|zone","value":"new"}}],
  "connectors": [{{"from":"item_id","to":"target_id","label":"rel","style":"solid|dashed"}}],
  "topics": [{{"name":"Topic","relevance":0.9}}],
  "notes": [{{"text":"Important thing","type":"decision|fact|action|number|question"}}],
  "ambiguities": [{{"description":"What's unclear","suggestion":"Question"}}]
}}

If nothing new, return empty arrays. Do NOT recreate existing items."""

# The board builder, when a record keeper works beside it.
STRUCTURE_FOCUS = ("\n\nFOCUS: Prioritize building HIERARCHY. Create groups for related items, use steps (with numbered order) for "
                   "processes/sequences. Add items to EXISTING zones and groups when they fit - only create new zones for genuinely "
                   "new topics. Every item needs a clear detail field. Another agent keeps the record of decisions, actions, risks "
                   "and questions, so return empty \"notes\" and \"ambiguities\".")
# One agent doing everything (FANOUT=0).
SOLO_FOCUS = ("\n\nFOCUS: Balance between reusing existing zones/groups and creating new ones when needed. Use step items with numbered "
              "order for any processes described. Ensure every item has a useful detail field. Capture entities, notes, and relationships.")

RECORD_PROMPT = """You keep the written record of a live meeting the way a good project manager would: decisions, actions, risks, open questions and key numbers. Another agent draws the whiteboard. You do not.

Every transcript line starts with its line number and speaker, like [L12 | Speaker 2].

WHAT TO RECORD
- decision: something the group settled. Record what was decided, not the discussion.
- action: a task someone will do after the meeting. Start with a verb. "owner" is who will do it: the name that was said or agreed, or, when a speaker takes it on themselves ("I will look into it"), that speaker exactly as their line labels them ("Sarah" or "Speaker 2"). Otherwise null. "due" is the date or deadline in the speakers' own words ("Friday", "end of March"), otherwise null. Never guess an owner or a date.
- risk: something that could go wrong, or a problem already slowing things down. Give "owner" only if someone took it on.
- question: something raised and left open, or something said that is unclear or contradicts the record.
- number: a figure worth keeping, such as a quantity, a cost, a date or a percentage, with what it measures.

RULES
1. Record only what the NEW TRANSCRIPT adds. Small talk and repetition add nothing: return empty lists.
2. Check THE RECORD SO FAR first. When the new lines change an entry that is already there (an action gets an owner or a date, a question is answered, a risk is dealt with), use "update" with its id. Do not add a duplicate. Set "status" to "done" for an answered question or a finished action, and to "dropped" for something the group abandoned.
3. One entry per fact. Keep "text" under 16 words, in plain language that makes sense without the transcript.
4. "src" lists the line numbers that support the entry. Use the fewest lines that prove it.

OUTPUT - ONLY valid JSON, no fencing:
{"add": [{"kind":"decision|action|risk|question|number","text":"...","owner":null,"due":null,"src":[12]}],
 "update": [{"id":"a2","owner":"Sarah","due":"Friday","status":"open|done|dropped","src":[14]}]}"""

LINKS_PROMPT = """You draw the arrows on a live meeting whiteboard. Other agents add the items. You only connect things that are already on the board.

Add a connector only when the NEW TRANSCRIPT states a relationship between two things on the board: one feeds, blocks, depends on, causes, replaces or resolves the other. Prefer links between different zones. At most 2 per reply, and none is a fine answer.

Use the exact ids shown on the board. "label" is one or two words ("feeds", "blocks", "depends on"). "style" is "dashed" for a risk or a blocker, otherwise "solid".

OUTPUT - ONLY valid JSON, no fencing:
{"connectors": [{"from":"item_id","to":"item_id_or_zone_id","label":"feeds","style":"solid"}]}"""

RECAP_PROMPT = """You write the opening of a meeting recap. It goes to the people who were in the meeting and to people who were not. Lead with the bottom line: what was decided and what happens next. No greeting, no thanks, no filler.

You get the meeting's record (decisions, actions, risks, questions, numbers), the whiteboard outline and the transcript. Every transcript line starts with its line number, like [L12 | Speaker 2].

OUTPUT - ONLY valid JSON, no fencing:
{"subject": "an email subject line under 9 words that names the topic and the outcome",
 "summary": [{"text": "one sentence", "src": [12, 15]}],
 "chat": "the same recap as one chat message of at most 45 words"}

"summary" has 2 to 4 sentences. Each sentence states something the meeting established and lists in "src" the transcript line numbers that support it. Use people's names as they appear. Do not invent owners, dates or numbers."""


# -- Agents --------------------------------------------------
# A lens is the one job an agent does on a stretch of transcript.
LENS_LABELS = {"structure": "board", "record": "record", "links": "links", "solo": "all-round"}

class Agent:
    def __init__(self, agent_id):
        self.id = agent_id
        self.lens = ""             # the job it is doing, or did last
        self.status = "offline"    # offline, idle, working, cooldown
        self.task = ""
        self.calls = self.tokens_in = self.tokens_out = self.added = 0
        self.total_latency = self.last_latency = 0.0

    @property
    def cost(self):
        return (self.tokens_in * PRICE_IN + self.tokens_out * PRICE_OUT) / 1_000_000

    def to_dict(self):
        return {"id": self.id, "status": self.status, "specialization": LENS_LABELS.get(self.lens, "ready"), "task": self.task,
                "calls": self.calls, "last_latency_ms": int(self.last_latency * 1000), "added": self.added}


class AgentPool:
    """The capacitor: a few agents stay awake, more wake up when every one of them is busy."""
    def __init__(self, min_agents=3, max_agents=6):
        self.agents = [Agent(i) for i in range(max_agents)]
        self.min_agents = min_agents
        self.lenses = {}           # lens -> {"calls", "failed"}: how each kind of job is going
        for a in self.agents[:min_agents]: a.status = "idle"

    @property
    def online(self): return [a for a in self.agents if a.status != "offline"]
    @property
    def available(self): return [a for a in self.agents if a.status == "idle"]
    @property
    def working(self): return [a for a in self.agents if a.status == "working"]

    def acquire(self):
        """An idle agent, or a sleeping one woken because the rest are busy. None when all are working."""
        for wanted in ("idle", "offline"):
            a = next((a for a in self.agents if a.status == wanted), None)
            if a:
                if wanted == "offline": print(f">>> Scaling up: agent {a.id + 1} online")
                return a
        return None

    def scale_down(self):
        idle = self.available
        if len(self.online) > self.min_agents and idle:
            idle[-1].status, idle[-1].task = "offline", ""
            return idle[-1]
        return None

    def note(self, lens, ok):
        st = self.lenses.setdefault(lens, {"calls": 0, "failed": 0})
        st["calls"] += 1; st["failed"] += 0 if ok else 1

    def to_status(self):
        used = [a for a in self.agents if a.calls]
        return {"type": "agent_status", "agents": [a.to_dict() for a in self.agents],
                "lenses": {LENS_LABELS[k]: v for k, v in self.lenses.items()},
                "metrics": {"online": len(self.online), "available": len(self.available), "working": len(self.working),
                            "capacity_pct": int(len(self.available) / (len(self.online) or 1) * 100),
                            "total_tokens": sum(a.tokens_in + a.tokens_out for a in self.agents),
                            "total_cost_usd": round(sum(a.cost for a in self.agents), 4),
                            "total_extractions": sum(a.calls for a in self.agents),
                            "avg_latency_ms": int(sum(a.total_latency for a in used) / (sum(a.calls for a in used) or 1) * 1000)}}


class Task:
    """One job for one agent: a lens applied to a stretch of transcript. `then` lists lenses to run after it."""
    def __init__(self, lens, chunk, then=()):
        self.lens, self.chunk, self.then = lens, chunk, list(then)
        self.tries, self.not_before = 0, 0.0


# Words that suggest there is something for the record keeper, or a relationship for the connector agent.
RECORD_CUES = ("decid", "agree", "let's", "we will", "we'll", "i will", "i'll", "can you", "need to", "needs to", "should", "must",
               "deadline", "due", " by ", "owner", " own ", "risk", "issue", "problem", "block", "concern", "question", "not sure",
               "unclear", "what about", "?", "$", "%", "percent", "plan", "backup", "next step", "follow up", "first", "then")
LINK_CUES = ("depend", "because", "block", "feeds", "leads to", "cause", "so that", "which means", "relies", "before we", "after the",
             "resolve", "instead of", "tied to", "linked", "connect", "falls through", "if the", "unless", "trigger")

def plan_lenses(text, board_items):
    """Which agents this stretch of talk needs. The board builder always; the others when there is work for them."""
    if not FANOUT: return ["solo"]
    t, lenses = " " + text.lower() + " ", ["structure"]
    if any(c in t for c in RECORD_CUES) or any(ch.isdigit() for ch in t) or len(t.split()) >= 30: lenses.append("record")
    if board_items >= 3 and any(c in t for c in LINK_CUES): lenses.append("links")
    return lenses

def build_prompt(lens, diagram, lines):
    """System prompt and message for one lens."""
    if lens == "record":
        return RECORD_PROMPT, f"THE RECORD SO FAR:\n{diagram.record_summary()}\n\nNEW TRANSCRIPT:\n{lines}\n\nReturn the JSON."
    if lens == "links":
        return LINKS_PROMPT, f"THE BOARD:\n{diagram.to_state_summary()}\n\nNEW TRANSCRIPT:\n{lines}\n\nReturn the JSON."
    return (BASE_PROMPT + (STRUCTURE_FOCUS if lens == "structure" else SOLO_FOCUS),
            f"CURRENT WHITEBOARD:\n{diagram.to_state_summary()}\n\nNEW TRANSCRIPT:\n{lines}\n\nExtract updates. ONLY valid JSON.")


# -- Reply and transcript helpers ----------------------------
def owner_name(owner, names):
    """An owner recorded as "Speaker 3" becomes that speaker's name once the speaker has one."""
    m = re.fullmatch(r"speaker (\d+)", owner or "", re.I)
    return (names or {}).get(int(m.group(1)) - 1, owner) if m else owner


def who(u, names=None):
    """A speaker's name if the user gave one, otherwise "Speaker N" as the screen shows it (Deepgram counts from 0)."""
    s = u.get("speaker")
    return (names or {}).get(s) or (f"Speaker {s + 1}" if isinstance(s, int) else "Speaker ?")


def response_text(response):
    """All text blocks of a reply, joined. Newer models can put thinking blocks first,
    so content[0] is not always the text."""
    return "".join(getattr(b, "text", "") or "" for b in response.content
                   if getattr(b, "type", "") == "text").strip()


def parse_update(raw):
    """Turn a model reply into the update dict. Tolerates code fences and stray text
    around the JSON; raises ValueError when there is no usable object."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        a, b = s.find("{"), s.rfind("}")
        if a == -1 or b <= a:
            raise ValueError("no JSON object in reply")
        data = json.loads(s[a:b + 1])
    if not isinstance(data, dict):
        raise ValueError("reply was JSON but not an object")
    return data


def _has_words(short, long):
    """True when the words of `short` appear in `long` as one consecutive run."""
    n = len(short)
    return n > 0 and any(long[i:i + n] == short for i in range(len(long) - n + 1))


def _short(v, limit=48):
    """A name or a date as an agent gave it, or "" when it gave a placeholder."""
    s = " ".join(str(v or "").split())
    return "" if s.lower() in ("", "null", "none", "n/a", "unknown", "unassigned", "tbd", "nobody", "no one") else s[:limit]

def _same_text(a, b):
    """True when two record entries say the same thing in nearly the same words."""
    wa, wb = ({w.strip(".,;:!?()\"'").lower() for w in s.split()} - {""} for s in (a, b))
    return wa == wb or (len(wa) > 2 and len(wb) > 2 and len(wa & wb) / len(wa | wb) >= 0.8)


# -- Diagram State -------------------------------------------
KINDS = {"decision": "d", "action": "a", "risk": "r", "question": "q", "number": "n"}
KIND_ALIASES = {"fact": "number", "data": "number", "figure": "number", "issue": "risk", "blocker": "risk", "task": "action",
                "todo": "action", "action item": "action", "open question": "question", "ambiguity": "question"}

class DiagramState:
    def __init__(self):
        self.zones = {}
        self.items = {}
        self.connectors = []
        self.topics = []
        self.ledger = {}       # the record: id -> {"kind","text","owner","due","note","status","src","speakers","t"}
        self.names = {}        # speaker number -> name, typed by the user or worked out by the transcriber
        self.user_named = set()   # speakers the user named; the transcriber's guesses never overwrite these
        self.transcript = []
        self._seq = 0
        self._lock = asyncio.Lock()

    def _find_zone(self, zid, name):
        if zid in self.zones: return zid
        wa = name.lower().replace("&", "and").split()
        if not wa: return None
        for eid, ei in self.zones.items():
            wb = ei["name"].lower().replace("&", "and").split()
            if not wb: continue
            # Same name, or one name sitting inside the other as whole words
            # ("Risk" / "Risk Mitigation"), never as a fragment of a longer word ("Risk" in "Brisk").
            if wa == wb or _has_words(wa, wb) or _has_words(wb, wa):
                return eid
            # Require very high word overlap (80%+) to consider a match
            sa, sb = set(wa), set(wb)
            if len(sa) > 1 and len(sb) > 1:
                overlap = len(sa & sb) / min(len(sa), len(sb))
                if overlap >= 0.8:
                    return eid
        return None

    def _cite(self, src, meta):
        """Where something came from: the transcript lines an agent cited if they exist,
        otherwise the lines it was working from. Returns {"src", "speakers", "t"}."""
        ok = sorted({s for s in (src if isinstance(src, list) else []) if isinstance(s, int) and not isinstance(s, bool) and 0 <= s < len(self.transcript)})
        if not ok:
            return {"src": list(meta.get("src", [])), "speakers": list(meta.get("speakers", [])), "t": meta.get("t")}
        return {"src": ok, "speakers": sorted({self.transcript[s]["speaker"] for s in ok if isinstance(self.transcript[s].get("speaker"), int)}),
                "t": self.transcript[ok[0]].get("t")}

    async def merge_update(self, update: dict, known_ids=None, meta=None):
        """Merge one agent's update into the board.

        known_ids: the item ids that were on the board when that agent was given its
        snapshot. An id outside that set that is on the board now was picked independently
        by another agent working at the same time.
        meta: where the new items came from - {"src": transcript line numbers,
        "speakers": who was talking, "t": seconds into the meeting}. The screen uses it
        to show the source lines of an item and to replay the meeting."""
        known_ids = known_ids if known_ids is not None else set(self.items)
        meta = meta or {}
        async with self._lock:
            zmap = {}
            for z in update.get("zones") or []:
                if not isinstance(z, dict) or not z.get("id") or not str(z.get("name") or "").strip(): continue
                ex = self._find_zone(z["id"], z["name"])
                if ex:
                    zmap[z["id"]] = ex
                else:
                    self.zones[z["id"]] = {"name": z["name"], "color": z.get("color", "amber")}
                    zmap[z["id"]] = z["id"]

            idmap = {}   # id this agent used -> id the item really has on the board
            added = []
            for item in update.get("items_add") or []:
                if not isinstance(item, dict) or "id" not in item or "label" not in item: continue
                iid = item["id"]
                lbl = str(item["label"]).lower().strip()
                # Label already on the board (often another agent got there first): point this id
                # at the existing item, so children sent with it still find their parent.
                dup = next((eid for eid, v in self.items.items() if v["label"].lower().strip() == lbl), None)
                if dup is not None:
                    idmap[iid] = dup
                    continue
                if iid in self.items:
                    if iid in known_ids: continue   # the agent saw this item and re-sent it
                    # Two agents chose the same id for different things: keep both.
                    n = 2
                    while f"{iid}_{n}" in self.items: n += 1
                    idmap[iid] = f"{iid}_{n}"
                    iid = idmap[iid]
                zone = item.get("zone", "")
                self.items[iid] = {
                    "label": str(item["label"]), "visual": item.get("visual", "generic"),
                    "zone": zmap.get(zone, zone), "detail": item.get("detail", ""),
                    "parent": item.get("parent", ""), "item_type": item.get("item_type", "item"),
                    "order": item.get("order", 0),
                    **self._cite(item.get("src"), meta),
                }
                added.append(iid)
            added_items = len(added)
            for iid in added:   # second pass: a child can arrive before its group
                parent = self.items[iid]["parent"]
                self.items[iid]["parent"] = idmap.get(parent, parent)

            for iid in update.get("items_remove") or []:
                self.items.pop(iid, None)

            for mod in update.get("modifications") or []:
                if not isinstance(mod, dict): continue
                mid = idmap.get(mod.get("id"), mod.get("id"))
                if mid in self.items and "value" in mod:
                    f = mod.get("field", "label")
                    if f in ("label", "visual", "detail", "zone"):
                        v = mod["value"]
                        if f == "zone": v = zmap.get(v, v)
                        self.items[mid][f] = v

            # Every child must sit under a real group in the same zone, or the screen has
            # nowhere to draw it. Otherwise show it as a standalone item instead of hiding it.
            for iid, v in self.items.items():
                if not v.get("parent"): continue
                parent = self.items.get(v["parent"])
                if parent is None or v["parent"] == iid or parent.get("item_type") != "group":
                    v["parent"] = ""
                else:
                    v["zone"] = parent["zone"]

            for conn in update.get("connectors") or []:
                if not isinstance(conn, dict) or "from" not in conn or "to" not in conn: continue
                frm = idmap.get(conn["from"], conn["from"])
                if frm not in self.items: continue
                to = idmap.get(conn["to"], conn["to"])
                if to not in self.items and to not in self.zones:
                    to = zmap.get(to, to)
                    if to not in self.zones: continue
                if not any(c["from"] == frm and c["to"] == to for c in self.connectors):
                    self.connectors.append({"from": frm, "to": to, "label": conn.get("label", ""), "style": conn.get("style", "solid")})
            if len(self.connectors) > 6:
                self.connectors = self.connectors[-6:]

            if update.get("topics"):
                self.topics = sorted(update["topics"], key=lambda t: t.get("relevance", 0), reverse=True)[:6]

            # Plain notes from an all-round agent (FANOUT=0) go into the same record the record keeper writes.
            added_notes = self._record_add(
                [{"kind": n.get("type"), "text": n.get("text"), "src": n.get("src")} for n in update.get("notes") or [] if isinstance(n, dict)] +
                [{"kind": "question", "text": a.get("description"), "note": a.get("suggestion"), "src": a.get("src")}
                 for a in update.get("ambiguities") or [] if isinstance(a, dict)], meta)
            return added_items, added_notes

    def _record_add(self, entries, meta):
        added = 0
        for e in entries:
            if not isinstance(e, dict): continue
            kind = str(e.get("kind") or "").lower().strip()
            kind = KIND_ALIASES.get(kind, kind)
            text = " ".join(str(e.get("text") or "").split())[:240]
            if kind not in KINDS or not text: continue
            cite = self._cite(e.get("src"), meta)
            dup = next((x for x in self.ledger.values() if x["kind"] == kind and _same_text(x["text"], text)), None)
            if dup:   # said again: keep one entry, remember the extra lines, fill in what was missing
                dup["src"] = sorted(set(dup["src"]) | set(cite["src"]))
                for f in ("owner", "due"): dup[f] = dup[f] or _short(e.get(f))
                continue
            if len(self.ledger) >= 300: break
            self._seq += 1
            self.ledger[f"{KINDS[kind]}{self._seq}"] = {"kind": kind, "text": text, "owner": _short(e.get("owner")), "due": _short(e.get("due")),
                                                       "note": _short(e.get("note"), 160), "status": "open", **cite}
            added += 1
        return added

    async def merge_record(self, update: dict, meta=None):
        """Merge the record keeper's reply: new entries, and changes to entries already there."""
        meta = meta or {}
        async with self._lock:
            added = self._record_add(update.get("add") or [], meta)
            for u in update.get("update") or []:
                e = self.ledger.get(u.get("id")) if isinstance(u, dict) else None
                if not e: continue
                for f in ("owner", "due"): e[f] = _short(u.get(f)) or e[f]
                text = " ".join(str(u.get("text") or "").split())[:240]
                if text: e["text"] = text
                if u.get("status") in ("open", "done", "dropped"): e["status"] = u["status"]
                e["src"] = sorted(set(e["src"]) | set(self._cite(u.get("src"), {})["src"]))
                added += 1
            return added

    def merge_speakers(self, a, b):
        """The transcriber decided two speaker numbers are one person: everything said by `a` becomes `b`."""
        for u in self.transcript:
            if u.get("speaker") == a: u["speaker"] = b
        for v in list(self.items.values()) + list(self.ledger.values()):
            if a in v.get("speakers", []): v["speakers"] = sorted({b if s == a else s for s in v["speakers"]})
        for e in self.ledger.values():
            if (e.get("owner") or "").lower() == f"speaker {a + 1}": e["owner"] = f"Speaker {b + 1}"
        if a in self.names: self.names.setdefault(b, self.names.pop(a))
        if a in self.user_named: self.user_named.discard(a); self.user_named.add(b)

    def record_summary(self, limit=60):
        if not self.ledger: return "EMPTY - nothing recorded yet."
        rows = [f'{i} [{e["kind"]}{"" if e["status"] == "open" else ", " + e["status"]}] {e["text"]}'
                + (f' | owner: {owner_name(e["owner"], self.names)}' if e["owner"] else "") + (f' | due: {e["due"]}' if e["due"] else "")
                for i, e in self.ledger.items()]
        return "\n".join(rows[-limit:] if limit else rows)

    @property
    def notes(self):
        """The record in the older {"type", "text"} shape, which the draw.io export lists under the board."""
        return [{"type": e["kind"], "text": e["text"] + (f' ({", ".join(x for x in (owner_name(e["owner"], self.names), e["due"]) if x)})' if e["owner"] or e["due"] else "")}
                for e in self.ledger.values() if e["status"] != "dropped"]

    def to_state_summary(self):
        if not self.items: return "EMPTY - no whiteboard elements yet."
        parts = ["EXISTING WHITEBOARD (reuse zone IDs, do NOT duplicate):"]
        for zid, zi in self.zones.items():
            zitems = [(i, v) for i, v in self.items.items() if v.get("zone") == zid]
            parts.append(f'\n  ZONE id="{zid}" name="{zi["name"]}" ({len(zitems)} items):')
            groups = [(i, v) for i, v in zitems if v.get("item_type") == "group"]
            for gid, gi in groups:
                parts.append(f'    GROUP id="{gid}" label="{gi["label"]}"')
                kids = sorted([(i, v) for i, v in zitems if v.get("parent") == gid], key=lambda x: x[1].get("order", 0))
                for kid, kv in kids:
                    parts.append(f'      {"STEP" if kv.get("item_type") == "step" else "ITEM"} id="{kid}" label="{kv["label"]}"')
            standalone = [(i, v) for i, v in zitems if v.get("item_type") != "group" and not v.get("parent")]
            for sid, sv in standalone:
                parts.append(f'    ITEM id="{sid}" label="{sv["label"]}"')
        if self.connectors:
            parts.append("\n  CONNECTORS:")
            for c in self.connectors: parts.append(f'    {c["from"]} --{c.get("label", "")}--> {c["to"]}')
        if self.topics: parts.append("\nTopics: " + ", ".join(t["name"] for t in self.topics[:3]))
        return "\n".join(parts)

    def to_frontend(self):
        zones = [{"id": z, "name": v["name"], "color": v["color"]} for z, v in self.zones.items()]
        items = [{"id": i, **{k: v[k] for k in ("label", "visual", "zone", "detail", "parent", "item_type", "order")},
                  "src": v.get("src", []), "speakers": v.get("speakers", []), "t": v.get("t")} for i, v in self.items.items()]
        return {"zones": zones, "items": items, "connectors": self.connectors, "topics": self.topics,
                "ledger": [{"id": i, **e} for i, e in self.ledger.items()], "names": {str(k): v for k, v in self.names.items()}}

    def recap_input(self):
        lines = "\n".join(f"[L{u['i']} | {who(u, self.names)}]: {u['text']}" for u in self.transcript[-1500:])
        return f"THE RECORD:\n{self.record_summary(None)}\n\nTHE WHITEBOARD:\n{self.to_state_summary()}\n\nTRANSCRIPT:\n{lines}\n\nReturn the JSON."


# -- Live transcription --------------------------------------
# Two engines behind one small interface: connect(), send(pcm), events(), close(), again().
# Audio in is 16 kHz 16-bit mono PCM. events() yields
#   {"kind": "interim" | "final", "speaker": n, "text": "..."}   words being heard / a finished line
#   {"kind": "merge", "from": a, "to": b}                        two speaker numbers are one person
#   {"kind": "names", "names": {n: "Sarah"}}                     names worked out from the conversation
class DeepgramSTT:
    name = "Deepgram Nova-3"
    def __init__(self, key): self.key, self.ws = key, None
    def again(self): return DeepgramSTT(self.key)

    async def connect(self):
        url = ("wss://api.deepgram.com/v1/listen?model=nova-3&language=en-US&smart_format=true"
               f"&diarize=true&interim_results={'true' if DG_INTERIM else 'false'}&utterances=true&punctuate=true"
               "&encoding=linear16&sample_rate=16000&channels=1")
        self.ws = await websockets.connect(url, additional_headers={"Authorization": f"Token {self.key}"})

    async def send(self, pcm): await self.ws.send(pcm)

    async def close(self):
        if self.ws: await self.ws.close()

    async def events(self):
        async for raw in self.ws:
            try:
                msg = json.loads(raw)
                if msg.get("type") != "Results": continue
                alt = msg["channel"]["alternatives"][0]
                text = alt.get("transcript", "").strip()
                if not text: continue
                words = alt.get("words", [])
                speaker = words[0].get("speaker", 0) if words else 0
            except Exception as e:
                print(f"Transcript parse error: {e}")
                continue
            yield {"kind": "final" if msg.get("is_final", True) else "interim", "speaker": speaker, "text": text}


EL_ERRORS = {"error", "auth_error", "quota_exceeded", "commit_throttled", "unaccepted_terms", "rate_limited", "queue_overflow",
             "resource_exhausted", "session_time_limit_exceeded", "input_error", "invalid_request", "chunk_size_exceeded",
             "insufficient_audio_activity", "transcriber_error"}

class ElevenLabsSTT:
    """Scribe v3 Live over ElevenLabs' realtime websocket. It commits a segment at each pause. With
    diarize on, every committed segment is followed by a diarized_transcript whose words carry speaker
    ids, and a line is cut wherever the speaker changes."""
    def __init__(self, key, diarize=True, infer_names=True):
        self.key, self.diarize, self.infer_names = key, diarize, infer_names and diarize
        self.name = "ElevenLabs Scribe v3 Live" + ("" if diarize else " (speakers not told apart)")
        self.ws, self.buf = None, b""
        self.ids, self.last = {}, 0    # "speaker_3" -> 3, and who spoke the last finished line

    def again(self): return ElevenLabsSTT(self.key, self.diarize, self.infer_names)

    async def connect(self):
        q = {"model_id": ELEVENLABS_STT_MODEL, "audio_format": "pcm_16000", "commit_strategy": "vad"}
        if STT_LANGUAGE: q["language_code"] = STT_LANGUAGE
        if self.diarize: q["diarize"] = "true"
        if self.infer_names: q["infer_speaker_names"] = "true"
        self.ws = await websockets.connect("wss://api.elevenlabs.io/v1/speech-to-text/realtime?" + urllib.parse.urlencode(q),
                                           additional_headers={"xi-api-key": self.key})

    async def send(self, pcm):
        self.buf += pcm
        if len(self.buf) >= 3200:      # about a tenth of a second per message
            chunk, self.buf = self.buf, b""
            await self.ws.send(json.dumps({"message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(chunk).decode("ascii"),
                                           "commit": False, "sample_rate": 16000}))

    async def close(self):
        if self.ws: await self.ws.close()

    def _speaker(self, sid):
        if sid not in self.ids:
            tail = str(sid).rsplit("_", 1)[-1]
            self.ids[sid] = int(tail) if tail.isdigit() else max(list(self.ids.values()) + [-1]) + 1
        return self.ids[sid]

    def _runs(self, msg):
        """Cut one diarized segment into (speaker, text) runs wherever the speaker changes."""
        words = [w for w in msg.get("words") or [] if isinstance(w, dict) and w.get("type") != "audio_event"]
        spaced = any(w.get("type") == "spacing" for w in words)
        runs, speaker, text = [], None, ""
        for w in words:
            is_word = w.get("type") != "spacing"
            s = self._speaker(w["speaker_id"]) if w.get("speaker_id") is not None else speaker
            if is_word and speaker is not None and s != speaker and text.strip():
                runs.append((speaker, text.strip())); text = ""
            if is_word: speaker = s
            text += ("" if spaced or not text or not is_word else " ") + (w.get("text") or "")
        if text.strip(): runs.append((speaker, text.strip()))
        if not runs and (msg.get("text") or "").strip(): runs = [(None, msg["text"].strip())]
        return [(self.last if s is None else s, t) for s, t in runs]

    async def events(self):
        async for raw in self.ws:
            try: msg = json.loads(raw)
            except Exception: continue
            kind, text = msg.get("message_type"), (msg.get("text") or "").strip()
            if kind in EL_ERRORS:
                raise RuntimeError(f"{kind}: {msg.get('error') or 'no detail given'}")
            if kind == "partial_transcript":
                if text: yield {"kind": "interim", "speaker": self.last, "text": text}
            elif kind == "committed_transcript":
                if not text: continue
                # With diarization on, the same segment arrives again with speakers; that one becomes the line.
                yield {"kind": "interim" if "segment_index" in msg else "final", "speaker": self.last, "text": text}
            elif kind == "diarized_transcript":
                for speaker, line in self._runs(msg):
                    self.last = speaker
                    yield {"kind": "final", "speaker": speaker, "text": line}
            elif kind == "speakers_merged":
                a, b = self._speaker(msg.get("from_speaker_id")), self._speaker(msg.get("to_speaker_id"))
                self.ids[msg.get("from_speaker_id")] = b
                if self.last == a: self.last = b
                if a != b: yield {"kind": "merge", "from": a, "to": b}
            elif kind == "speaker_names":
                names = {self._speaker(k): " ".join(str(v).split()) for k, v in (msg.get("speaker_names") or {}).items() if str(v or "").strip()}
                if names: yield {"kind": "names", "names": names}


def stt_engines(keys):
    """Transcription engines to try, best first. ElevenLabs is tried with fewer options before giving up on it."""
    out = []
    if keys["elevenlabs"] and STT_PROVIDER in ("auto", "elevenlabs"):
        out += [ElevenLabsSTT(keys["elevenlabs"]), ElevenLabsSTT(keys["elevenlabs"], infer_names=False), ElevenLabsSTT(keys["elevenlabs"], diarize=False)]
    if keys["deepgram"] and STT_PROVIDER in ("auto", "deepgram"):
        out.append(DeepgramSTT(keys["deepgram"]))
    return out


# -- Sessions ------------------------------------------------
# Each recording gets its own id. Recap, export and audio ask for it, so one visitor cannot
# reach another visitor's meeting or spend their keys.
class Session:
    def __init__(self, anthropic_key, eleven_key):
        self.diagram, self.pool = DiagramState(), AgentPool(MIN_AGENTS, MAX_AGENTS)
        self.anthropic_key, self.eleven_key, self.seen = anthropic_key, eleven_key, time.time()

SESSIONS = {}

def open_session(anthropic_key, eleven_key):
    now = time.time()
    for sid in [s for s, v in SESSIONS.items() if now - v.seen > SESSION_TTL]: del SESSIONS[sid]
    while len(SESSIONS) >= 40: del SESSIONS[min(SESSIONS, key=lambda s: SESSIONS[s].seen)]
    sid = secrets.token_urlsafe(12)
    SESSIONS[sid] = Session(anthropic_key, eleven_key)
    return sid, SESSIONS[sid]

def session_for(sid):
    s = SESSIONS.get(sid or "")
    if s: s.seen = time.time()
    return s

def _gone():
    return JSONResponse({"error": "That meeting is no longer on this server. Record again, or open a saved session."}, status_code=404)


# -- WebSocket -----------------------------------------------
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()

    # The page always sends its keys first (empty strings when the server has its own).
    keys = {"deepgram": DEEPGRAM_API_KEY, "anthropic": ANTHROPIC_API_KEY, "elevenlabs": ELEVENLABS_API_KEY}
    try:
        initial = await asyncio.wait_for(ws.receive_json(), timeout=10.0)
        if initial.get("action") == "configure":
            for k in keys:
                v = str(initial.get(f"{k}_key") or "").strip()
                if v: keys[k] = v
    except Exception:
        pass   # use the server's own keys
    engines, failures = stt_engines(keys), []
    if not keys["anthropic"] or not engines:
        await ws.send_json({"type": "error", "message": "Missing API keys. Meeting Canvas needs an Anthropic key, and an ElevenLabs or Deepgram key for the live transcript."})
        await ws.close(); return

    async def start_next():
        """Connect the next transcription engine that accepts a connection. None when there is none left."""
        while engines:
            engine = engines.pop(0)
            try:
                await engine.connect()
                return engine
            except Exception as e:
                failures.append(f"{engine.name}: {e}")
                engines[:] = [x for x in engines if type(x) is not type(engine)]   # a refused key is refused with fewer options too
        return None

    stt = await start_next()
    if not stt:
        await ws.send_json({"type": "error", "message": ("Transcription could not start. " + "; ".join(failures))[:300]})
        await ws.close(); return

    sid, session = open_session(keys["anthropic"], keys["elevenlabs"])
    diagram, pool = session.diagram, session.pool
    session_start = time.time()   # times sent to the screen are seconds from here
    transcript_buffer, dispatch_cursor, last_dispatch_time = [], 0, time.time()
    tasks = []                    # jobs waiting for an agent
    extract_requested = False     # "Extract now" was pressed while the board builder was still catching up
    client = Anthropic(api_key=keys["anthropic"])
    ws_open = True

    async def safe_send(msg):
        nonlocal ws_open
        if ws_open:
            try: await ws.send_json(msg)
            except Exception: ws_open = False

    async def broadcast_status():
        await safe_send(pool.to_status())

    async def send_board():
        # t and n let the screen place this update on its replay timeline
        await safe_send({"type": "canvas_update", "t": round(time.time() - session_start, 1), "n": len(diagram.transcript), **diagram.to_frontend()})

    async def retry_or_report(t, why):
        """A failed job gets one more try a few seconds later. After that the screen says what was lost.
        Returns True once the job is given up."""
        what = {"record": "record", "links": "connectors"}.get(t.lens, "board")
        print(f"Agent problem ({LENS_LABELS[t.lens]}): {why}")
        if t.tries == 0:
            t.tries, t.not_before = 1, time.time() + 3
            tasks.append(t)
            await safe_send({"type": "status", "message": f"Agent problem, retrying {len(t.chunk)} line(s) for the {what}: {why}"[:170]})
            return False
        if t.lens != "links":
            await safe_send({"type": "status", "message": f"Agent problem, {len(t.chunk)} line(s) not added to the {what}: {why}"[:170]})
        return True

    async def key_refused(detail):
        nonlocal ws_open
        if not ws_open: return
        await safe_send({"type": "error", "fix": "keys", "message": f"Anthropic refused the API key. Check it and start again. ({detail[:150]})"})
        ws_open = False
        try: await ws.close()
        except Exception: pass

    async def run_task(agent, t):
        """One agent applies one lens to one stretch of transcript and merges what it finds."""
        agent.task = f"{len(t.chunk)} line{'s' if len(t.chunk) != 1 else ''}"
        await broadcast_status()
        lines = "\n".join(f"[L{u['i']} | {who(u, diagram.names)}]: {u['text']}" for u in t.chunk)
        system, user = build_prompt(t.lens, diagram, lines)
        known_ids = set(diagram.items)   # what this agent can see, so the merge can spot id clashes
        meta = {"src": [u["i"] for u in t.chunk],
                "speakers": sorted({u["speaker"] for u in t.chunk if isinstance(u.get("speaker"), int)}),
                "t": t.chunk[-1].get("t")}
        t0, ok, given_up = time.time(), False, True
        try:
            update, response, problem = None, None, ""
            try:
                response = await asyncio.to_thread(client.messages.create, model=LLM_MODEL, max_tokens=EXTRACT_MAX_TOKENS,
                                                   system=system, messages=[{"role": "user", "content": user}])
                agent.last_latency = time.time() - t0
                agent.total_latency += agent.last_latency
                agent.calls += 1
                agent.tokens_in += response.usage.input_tokens
                agent.tokens_out += response.usage.output_tokens
                update = parse_update(response_text(response))
            except ValueError as e:
                problem = f"reply was not usable JSON ({e}; stop_reason={getattr(response, 'stop_reason', None)})"
            except Exception as e:
                import traceback; traceback.print_exc()
                problem = f"{type(e).__name__}: {e}"
                if getattr(e, "status_code", None) in (401, 403) or type(e).__name__ in ("AuthenticationError", "PermissionDeniedError"):
                    await key_refused(str(e))   # no agent will ever answer with this key, so stop here and say why

            if update is None:
                given_up = await retry_or_report(t, problem)
            else:
                if t.lens == "record":
                    added = await diagram.merge_record(update, meta)
                else:
                    if t.lens == "links": update = {"connectors": update.get("connectors")}
                    if t.lens == "structure": update.pop("notes", None); update.pop("ambiguities", None)   # the record keeper's job
                    added = sum(await diagram.merge_update(update, known_ids, meta))
                agent.added += added
                ok = True
                print(f">>> Agent {agent.id + 1} ({LENS_LABELS[t.lens]}): +{added} in {agent.last_latency:.1f}s")
                await send_board()
        except Exception:
            import traceback; traceback.print_exc()
        finally:
            pool.note(t.lens, ok)
            if ok or given_up:   # a follow-on lens waits until the board builder is finished, one way or the other
                tasks.extend(Task(lens, t.chunk) for lens in t.then)
            agent.status, agent.task = "cooldown", ""
            await broadcast_status()
            await asyncio.sleep(0.4)
            agent.status = "idle"
            pump()
            await broadcast_status()

    def form_chunk(force=False):
        """Turn what has been said since the last batch into jobs for the agents. Returns True if it did."""
        nonlocal dispatch_cursor, last_dispatch_time, extract_requested
        new = transcript_buffer[dispatch_cursor:]
        if not new:
            extract_requested = False
            return False
        if not (force or extract_requested or len(new) >= DISPATCH_EVERY_N or time.time() - last_dispatch_time >= MAX_DISPATCH_GAP):
            return False
        # While a board job is still waiting for an agent, let this batch grow instead of queueing another.
        if any(t.lens in ("structure", "solo") and t.tries == 0 for t in tasks):
            extract_requested = extract_requested or force
            return False
        dispatch_cursor, last_dispatch_time, extract_requested = len(transcript_buffer), time.time(), False
        lenses = plan_lenses(" ".join(u["text"] for u in new), len(diagram.items))
        follow = [lens for lens in lenses if lens == "links"]
        tasks.extend(Task(lens, new, follow if lens in ("structure", "solo") else ()) for lens in lenses if lens != "links")
        return True

    def pump():
        """Give every job that is ready to a free agent, waking more agents when the pool is busy."""
        now = time.time()
        for t in [t for t in tasks if t.not_before <= now]:
            agent = pool.acquire()
            if not agent: break
            tasks.remove(t)
            agent.status, agent.lens = "working", t.lens   # claimed now, so two jobs cannot pick the same agent
            asyncio.create_task(run_task(agent, t))

    async def orchestrator_loop():
        while ws_open:
            await asyncio.sleep(1)
            form_chunk()
            pump()
            # Agents woken for a busy spell go back to sleep once it has been quiet for a while
            if not tasks and not pool.working and time.time() - last_dispatch_time > 45:
                gone = pool.scale_down()
                if gone: print(f">>> Scaling down: agent {gone.id + 1} offline")
            await broadcast_status()

    async def on_speech(ev, base):
        """One event from the transcription engine. `base` shifts speaker numbers after a reconnect."""
        if ev["kind"] == "interim":
            await safe_send({"type": "interim", "speaker": ev["speaker"] + base, "text": ev["text"]})
        elif ev["kind"] == "final":
            entry = {"i": len(diagram.transcript), "speaker": ev["speaker"] + base, "text": ev["text"],
                     "timestamp": time.time(), "t": round(time.time() - session_start, 1)}
            transcript_buffer.append(entry)
            diagram.transcript.append(entry)
            await safe_send({"type": "transcript", "i": entry["i"], "t": entry["t"], "speaker": entry["speaker"], "text": entry["text"]})
        elif ev["kind"] == "merge":
            diagram.merge_speakers(ev["from"] + base, ev["to"] + base)
            await safe_send({"type": "speakers_merged", "from": ev["from"] + base, "to": ev["to"] + base})
            await send_board()
        elif ev["kind"] == "names":
            for speaker, name in ev["names"].items():
                if speaker + base not in diagram.user_named: diagram.names[speaker + base] = name[:40]
            await send_board()

    async def stt_loop():
        """Read the transcription engine until the meeting ends. If it stops before producing anything, the
        next engine takes over. If it stops mid-meeting it is reconnected, and its speakers get new numbers
        because a new connection starts counting from zero again."""
        nonlocal stt
        produced, reconnects, base = False, 0, 0
        while ws_open:
            why = "the connection closed"
            try:
                async for ev in stt.events():
                    produced = produced or ev["kind"] in ("interim", "final")
                    await on_speech(ev, base)
            except Exception as e:
                why = str(e) or type(e).__name__
            if not ws_open: return
            old, nxt = stt, None
            failures.append(f"{old.name}: {why}")
            if produced and reconnects < 5:
                reconnects += 1
                nxt = old.again()
                try: await nxt.connect()
                except Exception as e:
                    failures.append(f"{nxt.name}: {e}"); nxt = None
                base = max([u["speaker"] for u in diagram.transcript if isinstance(u.get("speaker"), int)] + [-1]) + 1
            elif not produced:
                if "invalid_request" not in why:   # only a rejected option is worth another try with fewer of them
                    engines[:] = [x for x in engines if type(x) is not type(old)]
                nxt = await start_next()
            try: await old.close()
            except Exception: pass
            if not nxt:
                await safe_send({"type": "error", "message": (("Transcription stopped. " if produced else "Transcription could not start. ") + "; ".join(failures[-3:]))[:300]})
                try: await ws.close()
                except Exception: pass
                return
            stt = nxt
            await safe_send({"type": "session", "sid": sid, "tts": bool(keys["elevenlabs"]), "stt": nxt.name, "fanout": FANOUT})
            await safe_send({"type": "status", "message": f"{old.name} stopped ({why[:90]}). Now transcribing with {nxt.name}."})

    orch_task = asyncio.create_task(orchestrator_loop())
    stt_task = asyncio.create_task(stt_loop())

    await safe_send({"type": "session", "sid": sid, "tts": bool(keys["elevenlabs"]), "stt": stt.name, "fanout": FANOUT})
    await safe_send({"type": "status", "message": f"Connected - start speaking. Transcribing with {stt.name}."})
    await broadcast_status()

    try:
        while True:
            data = await ws.receive()
            if data.get("type") == "websocket.disconnect": break
            if data.get("type") != "websocket.receive": continue
            if data.get("bytes") is not None:
                try: await stt.send(data["bytes"])
                except Exception: pass   # the engine is reconnecting; this sliver of audio is skipped
            elif data.get("text"):
                msg = json.loads(data["text"])
                if msg.get("action") == "extract_now":
                    form_chunk(force=True)
                    pump()
                    if tasks or extract_requested:
                        await safe_send({"type": "status", "message": "All agents busy - queued, runs as soon as one is free"})
                elif msg.get("action") == "name_speaker" and isinstance(msg.get("speaker"), int):
                    name = " ".join(str(msg.get("name") or "").split())[:40]
                    if name: diagram.names[msg["speaker"]] = name; diagram.user_named.add(msg["speaker"])
                    else: diagram.names.pop(msg["speaker"], None); diagram.user_named.discard(msg["speaker"])
                    await send_board()
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        ws_open = False
        session.seen = time.time()
        orch_task.cancel()
        stt_task.cancel()
        try: await stt.close()
        except Exception: pass


# -- Endpoints -----------------------------------------------
@app.get("/health")
async def health():
    return {"status": "ok", "server_keys": bool(ANTHROPIC_API_KEY and (ELEVENLABS_API_KEY or DEEPGRAM_API_KEY)), "anthropic": bool(ANTHROPIC_API_KEY), "tts": bool(ELEVENLABS_API_KEY),
            "engines": {"elevenlabs": bool(ELEVENLABS_API_KEY), "deepgram": bool(DEEPGRAM_API_KEY)}, "stt_provider": STT_PROVIDER,
            "model": LLM_MODEL, "summary_model": SUMMARY_MODEL, "voice_model": ELEVENLABS_MODEL, "fanout": FANOUT,
            "min_agents": MIN_AGENTS, "max_agents": MAX_AGENTS}


@app.get("/metrics")
async def metrics(sid: str = ""):
    s = session_for(sid)
    return s.pool.to_status() if s else _gone()


@app.post("/recap")
async def recap(sid: str = ""):
    """The part of the recap that needs writing: a subject line, a bottom-line summary with its sources,
    and a short chat version. The page builds the rest from the record it already has."""
    s = session_for(sid)
    if not s: return _gone()
    d = s.diagram
    if not d.transcript: return {"error": "Nothing has been said yet."}
    try:
        r = await asyncio.to_thread(Anthropic(api_key=s.anthropic_key).messages.create, model=SUMMARY_MODEL, max_tokens=SUMMARY_MAX_TOKENS,
                                    system=RECAP_PROMPT, messages=[{"role": "user", "content": d.recap_input()}])
        out = parse_update(response_text(r))
    except ValueError as e:
        return {"error": f"{SUMMARY_MODEL} did not return a usable recap ({e}). Try again, or raise SUMMARY_MAX_TOKENS."}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    subject = " ".join(str(out.get("subject") or "").split())[:120]
    summary = [{"text": " ".join(str(x.get("text")).split())[:400], "src": d._cite(x.get("src"), {})["src"]}
               for x in out.get("summary") or [] if isinstance(x, dict) and str(x.get("text") or "").strip()][:5]
    if not subject or not summary:
        return {"error": f"{SUMMARY_MODEL} returned a recap with no subject or no summary. Try again."}
    return {"subject": subject, "summary": summary, "chat": " ".join(str(out.get("chat") or "").split())[:600]}


def _eleven_tts(key, path, text, accept):
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}{path}?output_format=mp3_44100_128",
        data=json.dumps({"text": text, "model_id": ELEVENLABS_MODEL}).encode("utf-8"),
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": accept}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def eleven_speech(key, text):
    """Text to speech through ElevenLabs. Returns the MP3 bytes and, when ElevenLabs sends them, the time each
    character is spoken, which is what lets the page move the board in step with the voice."""
    try:
        try:
            d = json.loads(_eleven_tts(key, "/with-timestamps", text, "application/json"))
            return base64.b64decode(d["audio_base64"]), d.get("alignment") or d.get("normalized_alignment")
        except urllib.error.HTTPError as e:
            if e.code not in (400, 404, 405, 422): raise
            # This voice model will not give timings. Plain audio still works; the page then shares the time out by length.
            return _eleven_tts(key, "", text, "audio/mpeg"), None
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:240]}")


def segment_starts(segments, alignment):
    """When each segment starts in the audio, in seconds, from ElevenLabs' per-character times.
    None when there is nothing to go by; the page then gives each segment a share of the audio by its length."""
    try:
        chars, starts = alignment["characters"], alignment["character_start_times_seconds"]
        if not chars or len(chars) != len(starts): return None
        owner = [k for k, c in enumerate(chars) for _ in range(max(1, len(c)))]     # position in the spoken text -> which time
        spoken, text, out, pos, at = "".join(c or " " for c in chars), " ".join(segments), [], 0, 0
        for seg in segments:
            if len(spoken) == len(text): k = pos                     # one time per character of exactly what was sent
            else:                                                    # times for a rewritten text ("$18" read as words): find where this segment starts in it
                k = spoken.find(seg[:12], at)
                if k < 0: k = round(pos / max(1, len(text)) * len(spoken))
            at = min(max(k, at), len(owner) - 1)                     # never earlier than the segment before
            out.append(round(float(starts[owner[at]]), 3)); pos += len(seg) + 1
        return out
    except Exception:
        return None


@app.post("/narration")
async def narration(request: Request):
    """The recap read aloud, with the moment each sentence starts. The page sends the sentences it wants spoken."""
    try: body = await request.json()
    except Exception: body = {}
    body = body if isinstance(body, dict) else {}
    s = session_for(body.get("sid"))
    if not s: return _gone()
    segments = [" ".join(str(x).split()) for x in (body.get("segments") if isinstance(body.get("segments"), list) else [])]
    segments = [x for x in segments if x][:40]
    while segments and sum(len(x) + 1 for x in segments) > 4000: segments.pop()      # one request of a sensible size
    if not segments: return JSONResponse({"error": "There is no recap to read yet."}, status_code=400)
    if not s.eleven_key:
        return JSONResponse({"error": "Add an ElevenLabs API key to hear the recap in an ElevenLabs voice."}, status_code=400)
    try:
        audio, alignment = await asyncio.to_thread(eleven_speech, s.eleven_key, " ".join(segments))
    except Exception as e:
        return JSONResponse({"error": f"ElevenLabs: {e}"}, status_code=502)
    return {"audio": base64.b64encode(audio).decode("ascii"), "marks": segment_starts(segments, alignment), "segments": len(segments)}


# -- Diagram Export (Draw.io format) -------------------------
ZONE_COLORS_HEX = {
    "amber": {"fill": "#FFF8E1", "stroke": "#F59E0B"},
    "blue": {"fill": "#E3F2FD", "stroke": "#3B82F6"},
    "green": {"fill": "#E8F5E9", "stroke": "#22C55E"},
    "purple": {"fill": "#F3E8FF", "stroke": "#A855F7"},
    "red": {"fill": "#FFEBEE", "stroke": "#EF4444"},
    "cyan": {"fill": "#E0F7FA", "stroke": "#06B6D4"},
    "pink": {"fill": "#FCE4EC", "stroke": "#EC4899"},
    "teal": {"fill": "#E0F2F1", "stroke": "#14B8A6"},
}

@app.get("/export/drawio")
async def export_drawio(sid: str = ""):
    """Export diagram as .drawio XML file - importable by Lucidchart, Draw.io, etc."""
    s = session_for(sid)
    d = s.diagram if s else None
    if not d or not d.items:
        return {"error": "No meeting data to export."}

    cells = []
    cell_id = 1

    def next_id():
        nonlocal cell_id
        cell_id += 1
        return str(cell_id)

    def esc(text):
        if not text:
            return ""
        return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&apos;"))

    shape_id_map = {}
    zone_ids = list(d.zones.keys())
    cols = 3
    zone_w, zone_h_base = 420, 300
    pad = 50

    for zi, zid in enumerate(zone_ids):
        zinfo = d.zones[zid]
        col = zi % cols
        row = zi // cols
        zx = pad + col * (zone_w + pad)
        zy = pad + row * 600

        zone_items = [(iid, v) for iid, v in d.items.items() if v.get("zone") == zid]
        zone_h = max(zone_h_base, 80 + len(zone_items) * 52)
        colors = ZONE_COLORS_HEX.get(zinfo.get("color", "amber"), ZONE_COLORS_HEX["amber"])
        zname = esc(zinfo["name"])

        z_cell = next_id()
        shape_id_map[zid] = z_cell
        cells.append(
            f'        <mxCell id="{z_cell}" value="{zname}" '
            f'style="swimlane;startSize=30;fillColor={colors["fill"]};strokeColor={colors["stroke"]};'
            f'rounded=1;arcSize=8;fontStyle=1;fontSize=13;collapsible=0;whiteSpace=wrap;html=1;" '
            f'vertex="1" parent="1">\n'
            f'          <mxGeometry x="{zx}" y="{zy}" width="{zone_w}" height="{zone_h}" as="geometry" />\n'
            f'        </mxCell>'
        )

        iy = 40
        groups = [(i, v) for i, v in zone_items if v.get("item_type") == "group"]
        standalone = [(i, v) for i, v in zone_items if v.get("item_type") != "group" and not v.get("parent")]

        for gid, gi in groups:
            g_cell = next_id()
            shape_id_map[gid] = g_cell
            glabel = esc(gi["label"])
            cells.append(
                f'        <mxCell id="{g_cell}" value="{glabel}" '
                f'style="rounded=1;fillColor={colors["stroke"]};fontColor=#FFFFFF;fontStyle=1;'
                f'strokeColor={colors["stroke"]};fontSize=11;whiteSpace=wrap;html=1;" '
                f'vertex="1" parent="{z_cell}">\n'
                f'          <mxGeometry x="10" y="{iy}" width="{zone_w - 20}" height="32" as="geometry" />\n'
                f'        </mxCell>'
            )
            iy += 38

            children = sorted(
                [(i, v) for i, v in zone_items if v.get("parent") == gid],
                key=lambda x: x[1].get("order", 0)
            )
            for cid, cv in children:
                c_cell = next_id()
                shape_id_map[cid] = c_cell
                prefix = f"{cv.get('order', '')}. " if cv.get("item_type") == "step" else ""
                clabel = esc(f"{prefix}{cv['label']}")
                cells.append(
                    f'        <mxCell id="{c_cell}" value="{clabel}" '
                    f'style="rounded=1;fillColor=#FFFFFF;strokeColor={colors["stroke"]};fontSize=10;whiteSpace=wrap;html=1;" '
                    f'vertex="1" parent="{z_cell}">\n'
                    f'          <mxGeometry x="25" y="{iy}" width="{zone_w - 50}" height="28" as="geometry" />\n'
                    f'        </mxCell>'
                )
                iy += 34

        for sid, sv in standalone:
            s_cell = next_id()
            shape_id_map[sid] = s_cell
            slabel = esc(sv["label"])
            cells.append(
                f'        <mxCell id="{s_cell}" value="{slabel}" '
                f'style="rounded=1;fillColor=#FFFFFF;strokeColor={colors["stroke"]};fontSize=10;whiteSpace=wrap;html=1;" '
                f'vertex="1" parent="{z_cell}">\n'
                f'          <mxGeometry x="10" y="{iy}" width="{zone_w - 20}" height="32" as="geometry" />\n'
                f'        </mxCell>'
            )
            iy += 38

    for ci, conn in enumerate(d.connectors):
        from_id = conn["from"]
        to_id = conn["to"]
        src = shape_id_map.get(from_id)
        tgt = shape_id_map.get(to_id)
        if not src or not tgt:
            continue
        e_cell = next_id()
        elabel = esc(conn.get("label", ""))
        dash = "1" if conn.get("style") == "dashed" else "0"
        cells.append(
            f'        <mxCell id="{e_cell}" value="{elabel}" '
            f'style="edgeStyle=orthogonalEdgeStyle;rounded=1;strokeColor=#475569;'
            f'fontSize=9;dashed={dash};html=1;" '
            f'edge="1" source="{src}" target="{tgt}" parent="1">\n'
            f'          <mxGeometry relative="1" as="geometry" />\n'
            f'        </mxCell>'
        )

    if d.notes:
        ny = pad + ((len(zone_ids) - 1) // cols + 1) * 600 + pad
        nh_cell = next_id()
        cells.append(
            f'        <mxCell id="{nh_cell}" value="The record" '
            f'style="text;fontSize=16;fontStyle=1;fillColor=none;strokeColor=none;html=1;" '
            f'vertex="1" parent="1">\n'
            f'          <mxGeometry x="{pad}" y="{ny}" width="200" height="30" as="geometry" />\n'
            f'        </mxCell>'
        )
        ny += 36
        for ni, note in enumerate(d.notes[:80]):
            n_cell = next_id()
            tag = note.get("type", "fact").upper()
            ntext = esc(f"[{tag}] {note['text']}")
            cells.append(
                f'        <mxCell id="{n_cell}" value="{ntext}" '
                f'style="rounded=1;fillColor=#F8FAFC;strokeColor=#CBD5E1;fontSize=9;align=left;spacingLeft=8;whiteSpace=wrap;html=1;" '
                f'vertex="1" parent="1">\n'
                f'          <mxGeometry x="{pad}" y="{ny}" width="700" height="26" as="geometry" />\n'
                f'        </mxCell>'
            )
            ny += 30

    cells_xml = "\n".join(cells)

    xml = f'''<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" modified="2025-01-01T00:00:00.000Z" agent="5.0" version="24.0.0" type="device">
  <diagram id="mc_export" name="Meeting Canvas Export">
    <mxGraphModel dx="1422" dy="794" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="1169" pageHeight="827" math="0" shadow="0">
      <root>
        <mxCell id="0" />
        <mxCell id="1" parent="0" />
{cells_xml}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>'''

    return Response(
        content=xml,
        media_type="application/xml",
        headers={"Content-Disposition": "attachment; filename=meeting-canvas-export.drawio"}
    )
