import json
from pathlib import Path

import anthropic
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="AI Insurance Content Creator")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.mount("/static", StaticFiles(directory="static"), name="static")

client = anthropic.Anthropic()
MODEL = "claude-opus-4-7"


# ── Request models ──────────────────────────────────────────────────────────

class AgentProfile(BaseModel):
    name: str
    niche: str
    location: str
    target_audience: str
    tone: str


class CalendarRequest(BaseModel):
    profile: AgentProfile


class PostRequest(BaseModel):
    profile: AgentProfile
    calendar: str
    day_number: int


class ContentRequest(BaseModel):
    profile: AgentProfile
    post: str
    content_type: str   # "static" | "reel"
    platform: str


# ── Streaming helper ─────────────────────────────────────────────────────────

def sse_stream(system: str, prompt: str):
    """Yield Claude's text response as Server-Sent Events."""
    def _gen():
        with client.messages.stream(
            model=MODEL,
            max_tokens=2048,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield f"data: {json.dumps({'text': text})}\n\n"
        yield "data: [DONE]\n\n"

    return _gen()


SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index():
    return Path("static/index.html").read_text()


@app.post("/api/calendar")
def generate_calendar(req: CalendarRequest):
    """STEP 1 — Generate a 7-day insurance content calendar."""
    system = (
        "You are an expert insurance marketing strategist. "
        "You create compelling, platform-native social media content calendars "
        "that educate, build trust, and generate qualified leads for insurance agents."
    )
    prompt = f"""Create a 7-day social media content calendar for this insurance agent.

**Agent Profile (Context)**
- Name: {req.profile.name}
- Specialty: {req.profile.niche}
- Location: {req.profile.location}
- Target Audience: {req.profile.target_audience}
- Brand Tone: {req.profile.tone}

**Objective:** A varied, strategic 7-day plan that builds awareness and drives consultations.

**Content Mix Rules (Logic):**
- 40 % Educational (tips, how-to, myth-busting, FAQs)
- 30 % Engaging / Relatable (stories, questions, polls, behind-the-scenes)
- 20 % Promotional (services, free consultations, offers)
- 10 % Trust-Building (credentials, testimonials, social proof)

**Output Format — repeat exactly for every day:**

---
**DAY [N]: [CATCHY THEME TITLE]**
📌 Topic: [specific, actionable topic tailored to {req.profile.niche}]
🎯 Type: [Educational | Engaging | Promotional | Trust-Building]
💡 Key Message: [the one insight the audience must take away]
📝 Angle: [creative, fresh approach to present this topic]
#️⃣ Hashtags: #tag1 #tag2 #tag3 #tag4 #tag5
---

Generate all 7 days. Make every topic specific to {req.profile.niche} in {req.profile.location}."""

    return StreamingResponse(sse_stream(system, prompt), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/post")
def generate_post(req: PostRequest):
    """STEP 2 — Draft the perfect insurance post for the chosen day."""
    system = (
        "You are a master social media copywriter for insurance professionals. "
        "Every post you write follows the Hook → Value → CTA framework and "
        "feels authentic, not salesy. You craft copy that earns trust and drives action."
    )
    prompt = f"""Write a complete, publish-ready social media post for Day {req.day_number}.

**Agent Profile (Context)**
- Name: {req.profile.name}
- Specialty: {req.profile.niche}
- Location: {req.profile.location}
- Audience: {req.profile.target_audience}
- Tone: {req.profile.tone}

**Content Calendar (Inputs — for full context):**
{req.calendar}

**Objective:** Write the Day {req.day_number} post using Hook → Value → CTA.

**Logic / Rules:**
- HOOK: First 1–2 lines stop the scroll (bold question, stat, or story opener)
- VALUE: 3–5 punchy points, short sentences, relevant emojis
- CTA: One clear action (comment, DM, link, follow, share)
- 150–300 words — optimal for most platforms
- Line breaks every 2–3 lines for readability
- NO corporate jargon — be human

**Output:**

---
📱 **POST COPY** (ready to copy-paste):

[full post text here]

---
#️⃣ **HASHTAGS** (20 tags, grouped by category):
Local: #tag #tag #tag
Insurance: #tag #tag #tag #tag #tag
Niche: #tag #tag #tag #tag
Engagement: #tag #tag

---
🎯 **BREAKDOWN:**
• Hook Type: [Question / Statistic / Bold Claim / Story]
• Value Format: [Tips List / Story / FAQ / Myth-Bust / How-To]
• CTA Goal: [Engagement / Lead Gen / Awareness / Trust]"""

    return StreamingResponse(sse_stream(system, prompt), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/image-prompt")
def generate_image_prompt(req: ContentRequest):
    """STEP 3.1 — Generate an AI image prompt for a static post."""
    system = (
        "You are an expert AI image prompt engineer for professional insurance marketing. "
        "You write prompts that produce trustworthy, visually striking images "
        "optimised for Gemini Imagen and Dreamina model 4.1."
    )
    prompt = f"""Create AI image generation prompts for this insurance social media post.

**Context**
- Agent: {req.profile.name} | {req.profile.niche} | {req.profile.location}
- Platform: {req.platform}

**Post Content (Inputs):**
{req.post[:700]}

**Logic / Rules:**
- Professional, trustworthy visual — no text in image
- No generic stock-photo look
- Appropriate for {req.platform} audience
- Reflects the agent's brand tone: {req.profile.tone}
- Avoid AI-typical artifacts (no distorted faces, hands)

**Output:**

---
🎨 **PRIMARY PROMPT** (paste directly into Gemini or Dreamina):

[Full detailed prompt: subject, setting, lighting, style, mood, color palette, composition. NO text or logos in image.]

---
🔄 **ALTERNATIVE PROMPT** (different visual approach):

[Second option with different angle, composition, or setting]

---
⚙️ **TOOL SETTINGS:**
| Setting | Recommendation |
|---------|----------------|
| Tool | Gemini (activate banana 🍌 button) OR Dreamina (select model 4.1) |
| Aspect Ratio | {('1:1' if req.platform in ['instagram', 'facebook'] else '9:16' if req.platform == 'tiktok' else '1.91:1')} |
| Style | Photorealistic, professional |
| Negative prompt | text, watermark, stock photo, blurry, distorted hands |

---
💡 **3 PRO TIPS:**
1. [Tip specific to {req.platform} image best practices]
2. [Tip for insurance brand consistency and trust signals]
3. [Tip for getting the best output from the AI tool]"""

    return StreamingResponse(sse_stream(system, prompt), media_type="text/event-stream", headers=SSE_HEADERS)


@app.post("/api/video-script")
def generate_video_script(req: ContentRequest):
    """STEP 3.2 — Generate a video reel script for HeyGen."""
    system = (
        "You are an expert short-form video script writer for insurance professionals. "
        "You write punchy, engaging 35–45-second scripts that work perfectly "
        "with HeyGen AI avatars and drive real social media engagement."
    )
    prompt = f"""Write a complete video reel script for this insurance post.

**Context**
- Agent: {req.profile.name} | {req.profile.niche} | {req.profile.location}
- Platform: {req.platform}
- Audience: {req.profile.target_audience}
- Tone: {req.profile.tone}

**Post Content to Adapt (Inputs):**
{req.post[:700]}

**Logic / Rules:**
- Total duration: 35–45 seconds
- Hook must land in the first 3 seconds
- Short sentences — conversational, NOT formal
- One core message only — no information overload
- Vertical 9:16 format for {req.platform}
- Ready to paste into HeyGen script field

**Output:**

---
🎬 **VIDEO SCRIPT** (35–45 seconds)

⏱️ **[0:00 – 0:03] HOOK**
🖥️ TEXT OVERLAY: "[Bold on-screen text that grabs attention]"
🗣️ SPOKEN: "[Opening line — makes viewer stop scrolling instantly]"

⏱️ **[0:03 – 0:28] MAIN CONTENT**
🗣️ SPOKEN:
"[Sentence 1 — short, punchy.]
[Sentence 2 — builds on the hook.]
[Sentence 3 — key insight or tip.]
[Sentence 4 — relatable example or quick stat.]"
📹 VISUAL NOTE: [Brief b-roll or background suggestion for HeyGen]

⏱️ **[0:28 – 0:38] VALUE POINT**
🗣️ SPOKEN: "[The single most important takeaway]"
🖥️ TEXT OVERLAY: "[Key stat or benefit displayed on screen]"

⏱️ **[0:38 – 0:45] CALL TO ACTION**
🗣️ SPOKEN: "[Clear, specific next step for viewer]"
🖥️ TEXT OVERLAY: "[Contact info / follow CTA / link]"

---
⚙️ **HEYGEN SETTINGS:**
| Setting | Recommendation |
|---------|----------------|
| Avatar | Professional business attire, {req.profile.tone} demeanor |
| Background | Clean office OR branded solid color |
| Voice | Confident, {req.profile.tone} pacing |
| Captions | ON — auto-generated |
| Export format | Vertical 9:16, {req.platform} optimised |

---
📲 **3 CAPTION OPTIONS FOR THIS REEL:**

Option A (Story-driven): [Longer narrative caption that adds context]
Option B (Short & Punchy): [1–2 line caption with emojis]
Option C (Question / Engagement): [Caption ending with a question to drive comments]"""

    return StreamingResponse(sse_stream(system, prompt), media_type="text/event-stream", headers=SSE_HEADERS)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
