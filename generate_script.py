"""Stage 1: generate the 10-minute Hindi script for "मिशन 2027" with Gemini.

Setup:
    pip install -U google-genai pydantic
    Paste your key into the .env file next to this script: GEMINI_API_KEY=...

Usage:
    python generate_script.py                 # every act that has no file yet
    python generate_script.py --acts 2 3      # only these acts
    python generate_script.py --acts 2 --force  # regenerate an existing act

Each act is saved to script/act<N>.json. An existing file is never overwritten
without --force, so approved or hand-edited acts are safe. Once all six exist
they are merged into script/full_script.json.

Gemini writes the creative parts; this file guarantees the mechanical ones:
clip ids, durations that add up exactly, and word-for-word identical character
descriptions in every visual prompt.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"
OUT_DIR = ROOT / "script"
MODEL = "gemini-helium"
MAX_ATTEMPTS = 4

WORDS_PER_SECOND = 135 / 60
MAX_WORDS_PER_SECOND = 2.7  # about 160 WPM: the fastest any single clip may be
ACT_WORD_TOLERANCE = 0.10
MIN_CLIP_SECONDS, MAX_CLIP_SECONDS = 6, 10

TITLE = "मिशन 2027: जब जानवरों ने बनाया AI वाला भविष्य! (AI Agents & RAG की कहानी)"

STYLE = (
    "Pixar/Disney-inspired realistic 3D animation, detailed fur and fabric, "
    "futuristic cyberpunk-meets-cozy city, warm golden light mixed with neon cyan "
    "and blue holograms, volumetric light, shallow depth of field, 16:9 landscape. "
    "No subtitles, no captions, no spoken dialogue."
)

# English name -> the exact description added whenever that name is in a shot.
CHARACTERS = {
    "Chiku": (
        "a small, energetic brown monkey wearing futuristic cyan-rimmed smart "
        "glasses and holding a slim glowing glass tablet"
    ),
    "Golu": (
        "a friendly, slightly chubby brown bear wearing a crisp white baker's "
        "apron and a white chef hat, with a warm, expressive face"
    ),
    "Mimi": (
        "a wise, sleek snowy owl with a stylized cartoon design, a soft rounded face, "
        "large gentle amber eyes, a small beak and a kind smile, wearing big round brass "
        "spectacles that frame both eyes and a minimalist indigo vest"
    ),
    "Robo-Puppy": (
        "a sleek white-and-blue robotic companion dog with glowing blue LED eyes "
        "and hovering ear antennas"
    ),
    "AI Agent": (
        "a small floating holographic assistant, a palm-sized translucent cyan orb "
        "with two simple friendly glowing eyes and a thin ring of light around it"
    ),
}

# Labels that start each line of narration_hindi, so TTS can pick the voice.
SPEAKERS = ["नैरेटर", "चीकू", "गोलू", "मीमी", "रोबो-पप्पी", "एआई एजेंट"]

ACTS = {
    1: {
        "title": "2027 की सुबह (The Future Awakens)",
        "seconds": 90,
        "clips": 11,
        "beats": (
            "Time-lapse from the night of Dec 31, 2026 to the morning of Jan 1, 2027. "
            "Futuristic Animal City with flying delivery drones, cleaning robots and a "
            "giant sky hologram reading 'Happy New Year 2027'. Chiku and Robo-Puppy watch "
            "from their balcony. End on a hook: a panicked message from Golu's bakery."
        ),
    },
    2: {
        "title": "गोलू की परेशानी और AI Agent",
        "seconds": 120,
        "clips": 15,
        "beats": (
            "Golu's chaotic bakery, full of animal customers and mixed-up orders. Golu is "
            "overwhelmed. Chiku introduces a small floating holographic AI Agent that takes "
            "orders, adjusts the robotic oven temperatures and dispatches delivery drones on "
            "its own. Explain simply how an agent differs from a chatbot: it understands a "
            "goal, plans steps, uses tools and checks the result. Golu decides what to bake; "
            "the agent does the running around. End with Golu relaxed and smiling."
        ),
    },
    3: {
        "title": "जादुई लाइब्रेरी और RAG का कमाल",
        "seconds": 150,
        "clips": 19,
        "beats": (
            "Mimi's giant digital library, where physical book pages dissolve into glowing "
            "vector database nodes and similar meanings float close together. A water-supply "
            "crisis hits the city. A basic AI, answering from memory alone, confidently gives "
            "a wrong answer (explain hallucination). Mimi activates a RAG pipeline: search the "
            "city's archives, retrieve the real blueprint, then answer from it and show the "
            "source. The right valve is found and water flows again. Use the analogy of an "
            "open-book exam versus guessing from memory."
        ),
    },
    4: {
        "title": "रोबोट्स और जानवरों का टीमवर्क",
        "seconds": 120,
        "clips": 15,
        "beats": (
            "City-wide montage: robotic arms fix water pipes, deer and rabbits monitor AI "
            "traffic dashboards. Chiku explains that in 2027 AI Agents and RAG are teammates: "
            "RAG finds the right facts, agents act on them, and animals bring creativity, "
            "empathy and the final decision. Show one moment where an animal corrects or "
            "approves what an AI proposed."
        ),
    },
    5: {
        "title": "नया साल, नई शुरुआत",
        "seconds": 90,
        "clips": 11,
        "beats": (
            "Rooftop night celebration under 2027 fireworks. Golu shares a cake designed with "
            "AI. Everyone from the story is there. Mimi and Chiku face the camera with an "
            "inspiring message: don't fear the future, learn to build with it."
        ),
    },
    6: {
        "title": "आउट्रो (New Year Message)",
        "seconds": 30,
        "clips": 4,
        "beats": (
            "Slow cinematic crane shot pulling back from the rooftop into the starry sky as "
            "golden 3D text reveals 'Happy New Year 2027'. Warm New Year wish to the viewer "
            "and a friendly call to like, share and subscribe."
        ),
    },
}


class DraftClip(BaseModel):
    """What Gemini writes for one clip."""

    narration_hindi: str = Field(
        description="Spoken Hindi in Devanagari. One line per speaker, each 'label: text'."
    )
    action_en: str = Field(
        description="English. Setting, which characters are present (by name), and what moves."
    )
    camera_en: str = Field(description="English. Shot size, angle and camera movement.")
    lighting_en: str = Field(description="English. Light sources, colour and mood.")
    audio_cue: str = Field(description="English. Ambient sound effects and music mood.")


class Clip(BaseModel):
    """The final output format."""

    clip_id: str
    act: int
    duration_seconds: int = Field(ge=MIN_CLIP_SECONDS, le=MAX_CLIP_SECONDS)
    narration_hindi: str
    visual_prompt_en: str
    audio_cue: str


SYSTEM_INSTRUCTION = f"""\
You are a senior Hindi scriptwriter and 3D animation director. You are writing a
10-minute animated YouTube film for a general Indian audience, families included.
Title: {TITLE}

Hindi style:
- Natural spoken Hindi, the way a good storyteller talks. Short sentences. Everyday
  words, with common English loanwords where people really use them. Not textbook Hindi.
- Light humour and real emotion. Explain technical ideas through what is on screen.
- Devanagari only. No Latin letters and no digits, because a TTS voice reads this:
  write एआई एजेंट, रैग, वेक्टर डेटाबेस, दो हज़ार सत्ताईस.
- No emojis, stage directions, brackets or markdown in the narration.

Narration format:
- Every line is 'label: text'. Allowed labels: {", ".join(SPEAKERS)}.
- Put each speaker on a new line. At most two speakers in one clip.
- A sentence must finish inside its clip.

Visual rules:
- Each clip is generated on its own by a video model that cannot see the other clips.
  Describe the full setting every time. Never write "same as before" or "continues".
- One clear action per clip, possible within 6 to 10 seconds.
- Name characters exactly: {", ".join(CHARACTERS)}. Do not describe their looks or
  clothes: a fixed description is added automatically.
- Name a character only if visible in the shot. Any other animal needs its own
  short description.
"""


def get_api_key():
    """Read GEMINI_API_KEY from the environment, or else from the .env file."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and ENV_FILE.is_file():
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        sys.exit(f"No API key. Open {ENV_FILE} and paste your key after GEMINI_API_KEY=")
    return key


def spoken_lines(narration):
    """Split narration into (label, text) pairs; label is None if missing."""
    pairs = []
    for line in narration.strip().splitlines():
        if not line.strip():
            continue
        label, sep, text = line.partition(":")
        if sep and label.strip() in SPEAKERS:
            pairs.append((label.strip(), text.strip()))
        else:
            pairs.append((None, line.strip()))
    return pairs


def count_words(narration):
    """Count spoken words, ignoring speaker labels and lone punctuation."""
    text = " ".join(text for _, text in spoken_lines(narration))
    return sum(1 for token in text.split() if re.search(r"\w", token))


def allocate_durations(word_counts, total_seconds):
    """Give each clip 6-10 whole seconds, adding up to exactly total_seconds.

    Every spare second goes to whichever clip is currently the most rushed.
    """
    n = len(word_counts)
    if not n * MIN_CLIP_SECONDS <= total_seconds <= n * MAX_CLIP_SECONDS:
        raise ValueError(f"{n} clips cannot fill {total_seconds}s")
    durations = [MIN_CLIP_SECONDS] * n
    for _ in range(total_seconds - sum(durations)):
        open_clips = [i for i in range(n) if durations[i] < MAX_CLIP_SECONDS]
        durations[max(open_clips, key=lambda i: word_counts[i] / durations[i])] += 1
    return durations


def sentence(text):
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else text + "."


def build_visual_prompt(draft):
    """Join the shot description, exact character descriptions and fixed style."""
    shot = " ".join(
        [
            sentence(draft.action_en),
            "Camera: " + sentence(draft.camera_en),
            "Lighting: " + sentence(draft.lighting_en),
        ]
    )
    present = [
        f"{name} is {description}."
        for name, description in CHARACTERS.items()
        if re.search(rf"\b{re.escape(name)}\b", shot, re.IGNORECASE)
    ]
    characters = "Characters: " + " ".join(present) + " " if present else ""
    return f"{shot} {characters}Style: {STYLE}"


def build_clips(act, drafts):
    durations = allocate_durations(
        [count_words(d.narration_hindi) for d in drafts], ACTS[act]["seconds"]
    )
    return [
        Clip(
            clip_id=f"act{act}_clip{i:02d}",
            act=act,
            duration_seconds=seconds,
            narration_hindi=draft.narration_hindi.strip(),
            visual_prompt_en=build_visual_prompt(draft),
            audio_cue=draft.audio_cue.strip(),
        )
        for i, (draft, seconds) in enumerate(zip(drafts, durations), start=1)
    ]


def find_problems(act, clips):
    """Return readable problems; an empty list means the act is good."""
    problems = []
    seconds = sum(c.duration_seconds for c in clips)
    if seconds != ACTS[act]["seconds"]:
        problems.append(f"Durations add up to {seconds}s, need {ACTS[act]['seconds']}s.")

    total = sum(count_words(c.narration_hindi) for c in clips)
    target = ACTS[act]["seconds"] * WORDS_PER_SECOND
    low, high = target * (1 - ACT_WORD_TOLERANCE), target * (1 + ACT_WORD_TOLERANCE)
    if not low <= total <= high:
        problems.append(
            f"The act has {total} spoken words; it needs {low:.0f} to {high:.0f}."
        )

    for clip in clips:
        lines = spoken_lines(clip.narration_hindi)
        text = " ".join(t for _, t in lines)
        words = count_words(clip.narration_hindi)
        limit = int(clip.duration_seconds * MAX_WORDS_PER_SECOND)
        if not words:
            problems.append(f"{clip.clip_id}: narration is empty.")
        if words > limit:
            problems.append(f"{clip.clip_id}: {words} words is too fast; maximum {limit}.")
        if any(label is None for label, _ in lines):
            problems.append(f"{clip.clip_id}: a line does not start with an allowed label.")
        if len({label for label, _ in lines}) > 2:
            problems.append(f"{clip.clip_id}: more than two speakers.")
        if re.search(r"[A-Za-z0-9०-९]", text):
            problems.append(f"{clip.clip_id}: write Latin letters and digits as Hindi words.")
    return problems


def act_path(act):
    return OUT_DIR / f"act{act}.json"


def load_act(act):
    data = json.loads(act_path(act).read_text(encoding="utf-8"))
    return [Clip.model_validate(item) for item in data]


def save_clips(path, clips):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps([c.model_dump() for c in clips], ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8")


def build_request(act):
    spec = ACTS[act]
    words = round(spec["seconds"] * WORDS_PER_SECOND)
    outline = "\n".join(f"Act {n}: {a['title']}. {a['beats']}" for n, a in ACTS.items())
    earlier = [
        f"[{clip.clip_id}]\n{clip.narration_hindi}"
        for n in range(1, act)
        if act_path(n).exists()
        for clip in load_act(n)
    ]
    story_so_far = "\n".join(earlier) or "(nothing yet: this is the opening)"
    return f"""\
Full outline:
{outline}

Approved narration so far. Match its tone, continue from it, don't repeat its jokes:
{story_so_far}

Now write Act {act}: {spec["title"]}
- Exactly {spec["clips"]} clips, covering the act's story in order.
- About {words} spoken Hindi words in total, not counting speaker labels.
- Average {words / spec["clips"]:.0f} words per clip. Never fewer than 8 or more than 24.
"""


def generate_act(client, act):
    count = ACTS[act]["clips"]
    schema = {
        "type": "array",
        "minItems": count,
        "maxItems": count,
        "items": DraftClip.model_json_schema(),
    }
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_json_schema=schema,
    )
    request = build_request(act)
    feedback = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"Act {act}: asking {MODEL} (attempt {attempt}/{MAX_ATTEMPTS})...")
        response = client.models.generate_content(
            model=MODEL, contents=request + feedback, config=config
        )
        text = response.text or ""
        try:
            drafts = [DraftClip.model_validate(item) for item in json.loads(text)]
            clips = build_clips(act, drafts)
            problems = find_problems(act, clips)
        except (ValueError, TypeError, ValidationError) as exc:
            reason = response.candidates[0].finish_reason if response.candidates else "blocked"
            problems = [f"Unusable response (finish reason: {reason}): {exc}"]
        if not problems:
            return clips
        print("  needs fixing:\n    " + "\n    ".join(problems))
        feedback = (
            f"\nYour previous draft:\n{text}\n\nFix these problems and return the whole "
            "act again:\n- " + "\n- ".join(problems)
        )
    raise RuntimeError(f"Act {act} still had problems after {MAX_ATTEMPTS} attempts.")


def report(act, clips):
    words = sum(count_words(c.narration_hindi) for c in clips)
    seconds = sum(c.duration_seconds for c in clips)
    print(
        f"Act {act}: {len(clips)} clips, {seconds}s, {words} words, "
        f"{words / seconds * 60:.0f} WPM"
    )


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Hindi output on Windows consoles

    parser = argparse.ArgumentParser(description="Generate the Mission 2027 script.")
    parser.add_argument("--acts", type=int, nargs="+", choices=list(ACTS), default=list(ACTS))
    parser.add_argument("--force", action="store_true", help="overwrite existing acts")
    args = parser.parse_args()

    client = None
    for act in sorted(set(args.acts)):
        if act_path(act).exists() and not args.force:
            clips = load_act(act)
            print(f"Act {act}: keeping existing {act_path(act).name}")
            for problem in find_problems(act, clips):
                print(f"  warning: {problem}")
        else:
            if client is None:
                client = genai.Client(
                    api_key=get_api_key(),
                    http_options=types.HttpOptions(
                        timeout=600_000,  # milliseconds
                        retry_options=types.HttpRetryOptions(attempts=5),
                    ),
                )
            try:
                clips = generate_act(client, act)
            except (errors.APIError, RuntimeError) as exc:
                sys.exit(f"Stopped at act {act}: {exc}\nFinished acts are saved; run again to resume.")
            save_clips(act_path(act), clips)
        report(act, clips)

    if all(act_path(act).exists() for act in ACTS):
        everything = [clip for act in ACTS for clip in load_act(act)]
        save_clips(OUT_DIR / "full_script.json", everything)
        print(f"Merged {len(everything)} clips into {OUT_DIR / 'full_script.json'}")


if __name__ == "__main__":
    main()
