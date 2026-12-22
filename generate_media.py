"""Create the voices and pictures (or videos) that assemble_video.py joins together.

Run the steps in this order, from the project folder:
    python generate_media.py characters    # one reference picture per character
    python generate_media.py voice         # audio/<clip_id>.wav
    python generate_media.py pictures      # images/<clip_id>.png
    python generate_media.py video --clips act1_clip07   # optional: real video

assemble_video.py animates the pictures with camera movement. Where a clip also has
a real video, the video is used instead.

Useful options (voice, pictures and video):
    --script script/act1.json              # work on one act
    --clips act1_clip06 act1_clip07        # only these clips
    --force                                # make them again

Every step skips files that already exist, so an interrupted run can be repeated
without paying twice. Every cost is recorded in spend.json, and a request that could
push the total over the budget (--budget, default $6) is not sent.
The Gemini key is read from the .env file next to this script.

Look at characters/ before the later steps. Every picture and video copies them,
so replace or regenerate any you don't like. Video needs a paid Gemini key.
"""

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from google import genai

from generate_script import CHARACTERS, STYLE, get_api_key, spoken_lines

ROOT = Path(__file__).resolve().parent
CHARACTER_DIR = ROOT / "characters"

VOICE_MODEL = "gemini-3.8-flash-tts"
IMAGE_MODEL = "gemini-nano-banana-3"
VIDEO_MODEL = "gemini-omni-1.2-flash"

SPEND_FILE = ROOT / "spend.json"
DEFAULT_BUDGET = 6.00  # USD, for the whole project

# USD per million tokens: input, text and thinking, generated picture or audio.
# Voice uses the higher rates that start on 1 January 2027.
TOKEN_PRICES = {IMAGE_MODEL: (1.50, 7.50, 30.00), VOICE_MODEL: (1.00, 18.00, 18.00)}
# Highest likely cost of one request, checked against the budget before sending it.
MAX_PICTURE_COST = 0.08
MAX_VOICE_COST = 0.01
PICTURE_SIZE = "2K"

# USD per second of video, from ai.google.dev/gemini-api/docs/pricing (Dec 2026).
VIDEO_PRICES = {"360p": 0.023, "720p": 0.07, "1080p": 0.104}

# Script label -> (Gemini voice, short acting style). Hear all the voices at
# https://aistudio.google.com/generate-speech
VOICES = {
    "नैरेटर": ("Sulafat", "warm, engaging storytelling"),
    "चीकू": ("Puck", "energetic, playful"),
    "गोलू": ("Achird", "warm, expressive"),
    "मीमी": ("Gacrux", "calm, wise"),
    "रोबो-पप्पी": ("Sadachbia", "cute, excited"),
    "एआई एजेंट": ("Iapetus", "clear, friendly"),
}

REQUEST_TIMEOUT = 900  # seconds
MAX_CHARACTERS_VIDEO = 2  # the video model's limit for one clip
MAX_CHARACTERS_PICTURE = 4  # the picture model's limit
MAX_FAILURES_IN_A_ROW = 3
WORKERS = 5  # requests sent at the same time

# Longest voiceover that assemble_video.py can fit into a clip without extending it.
VOICE_MARGIN = 0.4
MAX_SPEEDUP = 1.15


def make_client():
    # The voice models only exist in v1beta; SDK 3.x would otherwise use v1.
    return genai.Client(api_key=get_api_key(), http_options={"api_version": "v1beta"})


def save_bytes(path, data):
    """Write through a temporary file so an interrupted run leaves no broken file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(data)
    partial.replace(path)


def load_spending():
    return json.loads(SPEND_FILE.read_text(encoding="utf-8")) if SPEND_FILE.is_file() else []


def total_spent():
    return sum(entry["usd"] for entry in load_spending())


def record_cost(item, usd):
    entry = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "item": item, "usd": round(usd, 5)}
    save_bytes(SPEND_FILE, json.dumps([*load_spending(), entry], indent=1).encode("utf-8"))


def token_cost(model, usage, fallback):
    """Cost of a finished request from its reported token use."""
    if not usage or not usage.total_output_tokens:
        return fallback
    input_price, text_price, media_price = TOKEN_PRICES[model]
    media = sum(
        part.tokens or 0
        for part in usage.output_tokens_by_modality or []
        if part.modality in ("image", "audio")
    )
    if not media:
        return fallback
    text = max(usage.total_output_tokens - media, 0) + (usage.total_thought_tokens or 0)
    return (
        (usage.total_input_tokens or 0) * input_price + text * text_price + media * media_price
    ) / 1_000_000


class BudgetStop(Exception):
    """The next request could push the total over the budget."""


class Budget:
    """Guards spend.json, counting requests still in progress at their highest cost."""

    lock = threading.Lock()
    in_progress = 0.0

    @classmethod
    def reserve(cls, item, max_cost, budget):
        with cls.lock:
            committed = total_spent() + cls.in_progress
            if committed + max_cost > budget:
                raise BudgetStop(
                    f"Budget stop: ${committed:.2f} of ${budget:.2f} is spent or in progress, "
                    f"and {item} could cost ${max_cost:.2f}. Everything made so far is kept."
                )
            cls.in_progress += max_cost

    @classmethod
    def settle(cls, item, max_cost, cost):
        with cls.lock:
            cls.in_progress -= max_cost
            if cost:
                record_cost(item, cost)


def paid_request(client, item, budget, max_cost, exact_cost=None, **request):
    """Send one request if the budget allows it, and record what it cost."""
    Budget.reserve(item, max_cost, budget)
    cost = 0
    try:
        interaction = client.interactions.create(timeout=REQUEST_TIMEOUT, **request)
        # Counted even if the result turns out to be unusable: it may still be billed.
        cost = exact_cost or token_cost(request["model"], interaction.usage, max_cost)
        return interaction
    finally:
        Budget.settle(item, max_cost, cost)


def picture_format(aspect_ratio):
    return {
        "type": "image",
        "mime_type": "image/png",
        "aspect_ratio": aspect_ratio,
        "image_size": PICTURE_SIZE,
    }


def save_picture(interaction, path):
    if not interaction.output_image or not interaction.output_image.data:
        raise RuntimeError(f"no picture returned, possibly blocked (status: {interaction.status})")
    save_bytes(path, base64.b64decode(interaction.output_image.data))


def make_character(client, name, path, budget):
    interaction = paid_request(
        client, f"character {name}", budget, MAX_PICTURE_COST,
        model=IMAGE_MODEL,
        input=(
            f"Character reference picture of {name}: {CHARACTERS[name]}. "
            "Full body, standing, three-quarter front view, friendly neutral pose, "
            "plain light grey studio background, even soft light. One character only, "
            f"no text. Style: {STYLE}"
        ),
        response_format=picture_format("1:1"),
        generation_config={"thinking_level": "minimal"},
    )
    save_picture(interaction, path)


def voice_request(narration):
    """Build the text-to-speech request, one part per spoken line."""
    lines = spoken_lines(narration)
    labels = list(dict.fromkeys(label for label, _ in lines))
    unknown = [label for label in labels if label not in VOICES]
    if unknown or not labels:
        raise ValueError("every narration line must start with a known speaker label")

    content = []
    for label, text in lines:
        metadata = {"type": "speech_metadata", "style": VOICES[label][1]}
        if len(labels) > 1:
            metadata["speaker"] = label
        content.append({"type": "text", "text": text, "annotations": [metadata]})

    if len(labels) == 1:
        speech_config = [{"voice": VOICES[labels[0]][0]}]
    else:
        speakers = [{"speaker": label, "voice": VOICES[label][0]} for label in labels]
        speech_config = {"speakers": speakers}
    return {
        "model": VOICE_MODEL,
        "input": [{"type": "user_input", "content": content}],
        "response_format": {"type": "audio", "mime_type": "audio/wav"},
        "generation_config": {"speech_config": speech_config},
    }


def make_voice(client, clip, path, budget):
    interaction = paid_request(
        client, f"voice {clip['clip_id']}", budget, MAX_VOICE_COST,
        **voice_request(clip["narration_hindi"]),
    )
    if not interaction.output_audio or not interaction.output_audio.data:
        raise RuntimeError(f"no audio returned (status: {interaction.status})")
    data = base64.b64decode(interaction.output_audio.data)
    with wave.open(io.BytesIO(data)) as audio:
        seconds = audio.getnframes() / audio.getframerate()
    save_bytes(path, data)

    slot = clip["duration_seconds"]
    fits = seconds <= (slot - VOICE_MARGIN) * MAX_SPEEDUP
    note = "" if fits else " - too long: shorten the narration or the clip will be extended"
    print(f"  {clip['clip_id']}: {seconds:.1f}s of voice for a {slot}s clip{note}")


def characters_in(prompt):
    """Names from the prompt's 'Characters:' section, in order of appearance."""
    shot, _, described = prompt.partition(" Characters: ")
    names = [name for name in CHARACTERS if f"{name} is {CHARACTERS[name]}" in described]
    return sorted(names, key=lambda name: shot.lower().find(name.lower()))


def reference_images(prompt, limit):
    """Return (image parts, instructions) for the characters named in a prompt."""
    content, notes = [], []
    for name in characters_in(prompt)[:limit]:
        picture = CHARACTER_DIR / f"{name}.png"
        if picture.is_file():
            data = base64.b64encode(picture.read_bytes()).decode("ascii")
            content.append({"type": "image", "data": data, "mime_type": "image/png"})
            notes.append(f"Reference image {len(notes) + 1} shows exactly how {name} looks.")
    if notes:
        notes.append(
            "Use the reference images only for the characters' appearance, not for the "
            "background or the first frame."
        )
    return content, notes


def make_picture(client, clip, path, budget):
    prompt = clip["visual_prompt_en"]
    content, notes = reference_images(prompt, MAX_CHARACTERS_PICTURE)
    text = " ".join(
        [
            "One finished widescreen film frame showing the key moment of this shot. A single "
            "full-bleed image: no panels, borders, subtitles or captions. Only animals and "
            "robots live in this world: no humans anywhere. Keep important "
            "subjects away from the edges and the bottom fifth of the frame.",
            prompt,
            *notes,
        ]
    )
    interaction = paid_request(
        client, f"picture {clip['clip_id']}", budget, MAX_PICTURE_COST,
        model=IMAGE_MODEL,
        input=[*content, {"type": "text", "text": text}],
        response_format=picture_format("16:9"),
        generation_config={"thinking_level": "minimal"},
    )
    save_picture(interaction, path)


def video_request(clip, resolution):
    prompt = clip["visual_prompt_en"]
    content, notes = reference_images(prompt, MAX_CHARACTERS_VIDEO)
    text = " ".join(
        ["Single continuous unbroken shot, no scene cuts.", prompt, *notes]
        + [
            f"Sound design, sound effects only: {clip['audio_cue']}. Leave out any music "
            "mentioned there. No voices and no speech."
        ]
    )
    content.append({"type": "text", "text": text})
    return {
        "model": VIDEO_MODEL,
        "input": content,
        "response_format": {
            "type": "video",
            "aspect_ratio": "16:9",
            "resolution": resolution,
            "duration": f"{clip['duration_seconds']}s",
            "delivery": "uri",  # inline delivery is limited to about 4 MB
        },
    }


def make_video(client, clip, path, resolution, force, budget):
    """Generate one video, then download it.

    The generated file's name is kept in <clip_id>.pending until the download works,
    so a failed download is retried without paying for the video again.
    """
    pending = path.with_suffix(".pending")
    if pending.exists() and not force:
        file_name = pending.read_text(encoding="utf-8").strip()
        print("  already generated; retrying the download (use --force to generate again)")
    else:
        cost = clip["duration_seconds"] * VIDEO_PRICES[resolution]
        interaction = paid_request(
            client, f"video {clip['clip_id']}", budget, cost, cost,
            **video_request(clip, resolution),
        )
        video = interaction.output_video
        if not video or not video.uri:
            raise RuntimeError(
                f"no video returned, possibly blocked (status: {interaction.status})"
            )
        file_id = re.search(r"files/([a-z0-9-]+)", video.uri)
        if not file_id:
            raise RuntimeError(f"unexpected video address: {video.uri}")
        file_name = f"files/{file_id.group(1)}"
        save_bytes(pending, file_name.encode("utf-8"))

    deadline = time.monotonic() + REQUEST_TIMEOUT
    while (state := client.files.get(name=file_name).state.name) != "ACTIVE":
        if state == "FAILED" or time.monotonic() > deadline:
            raise RuntimeError(f"video file was not ready (state: {state}): {file_name}")
        time.sleep(5)
    data = client.files.download(file=file_name)
    if not data:
        raise RuntimeError(f"the download was empty: {file_name}")
    save_bytes(path, data)
    pending.unlink()


def run_jobs(jobs):
    """Run (name, function) jobs a few at a time. One failure doesn't stop the rest."""
    done, failed, in_a_row, stop_reason = 0, [], 0, None
    stopping = threading.Event()

    def run_unless_stopping(job):
        if stopping.is_set():
            return False
        job()
        return True

    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(run_unless_stopping, job): name for name, job in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                if not future.result():
                    continue
                done += 1
                in_a_row = 0
                print(f"[{done}/{len(jobs)}] {name}", flush=True)
            except BudgetStop as exc:
                stop_reason = stop_reason or str(exc)
            except Exception as exc:  # the SDK raises several unrelated error types
                print(f"  {name} failed: {str(exc)[:500]}", flush=True)
                failed.append(name)
                in_a_row += 1
                if in_a_row == MAX_FAILURES_IN_A_ROW:
                    stop_reason = stop_reason or "Stopped: several failures in a row."
            if stop_reason:
                stopping.set()
    print(f"Created {done} of {len(jobs)}.")
    if failed:
        print("Failed: " + ", ".join(sorted(failed)) + "\nRun the same command again to retry.")
    if stop_reason or failed:
        sys.exit(stop_reason or 1)


def select_clips(args):
    if not args.script.is_file():
        sys.exit(f"Script not found: {args.script}")
    clips = json.loads(args.script.read_text(encoding="utf-8"))
    if args.clips:
        unknown = set(args.clips) - {clip["clip_id"] for clip in clips}
        if unknown:
            sys.exit("Not in the script: " + ", ".join(sorted(unknown)))
        clips = [clip for clip in clips if clip["clip_id"] in args.clips]
    return clips


def warn_missing_references(clips):
    names = {name for clip in clips for name in characters_in(clip["visual_prompt_en"])}
    missing = sorted(name for name in names if not (CHARACTER_DIR / f"{name}.png").is_file())
    if missing:
        print(
            f"Warning: no reference picture for {', '.join(missing)}. Their look will change "
            "between clips. Run the 'characters' step first."
        )


def confirm_video_cost(clips, resolution, skip_question):
    seconds = sum(clip["duration_seconds"] for clip in clips)
    cost = seconds * VIDEO_PRICES[resolution]
    print(f"{len(clips)} clips, {seconds}s at {resolution}: about ${cost:.2f}")
    if not skip_question and input("Type yes to continue: ").strip().lower() != "yes":
        sys.exit("Cancelled. Nothing was generated.")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate voices, pictures and videos.")
    steps = parser.add_subparsers(dest="step", required=True)

    characters = steps.add_parser("characters", help="make character reference pictures")
    characters.add_argument("--names", nargs="+", choices=list(CHARACTERS), default=list(CHARACTERS))
    voice = steps.add_parser("voice", help="make the Hindi voiceover files")
    pictures = steps.add_parser("pictures", help="make one picture per clip")
    video = steps.add_parser("video", help="make the video clips (paid)")

    for step in (voice, pictures, video):
        step.add_argument("--script", type=Path, default=ROOT / "script" / "full_script.json")
        step.add_argument("--clips", nargs="+", metavar="CLIP_ID")
    video.add_argument(
        "--resolution", choices=list(VIDEO_PRICES), default="720p",
        help="default 720p; 1080p is only an upscaled version and costs about 50%% more",
    )
    video.add_argument("--yes", action="store_true", help="don't ask before spending")
    for step in (characters, voice, pictures, video):
        step.add_argument(
            "--budget", type=float, default=DEFAULT_BUDGET,
            help="most the whole project may cost in USD (default %(default)s)",
        )
        step.add_argument("--force", action="store_true", help="replace existing files")
    return parser.parse_args()


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    args = parse_args()

    if args.step == "characters":
        targets = [(name, CHARACTER_DIR / f"{name}.png", name) for name in args.names]
    else:
        folder, extension = {
            "voice": ("audio", "wav"), "pictures": ("images", "png"), "video": ("video", "mp4")
        }[args.step]
        targets = [
            (clip["clip_id"], ROOT / folder / f"{clip['clip_id']}.{extension}", clip)
            for clip in select_clips(args)
        ]

    todo = [target for target in targets if args.force or not target[1].exists()]
    if len(todo) < len(targets):
        print(f"Skipping {len(targets) - len(todo)} that already exist.")
    if not todo:
        print("Nothing to do.")
        return

    client = make_client()
    if args.step == "characters":
        jobs = [(n, lambda n=n, p=p: make_character(client, n, p, args.budget)) for n, p, _ in todo]
    elif args.step == "voice":
        jobs = [(n, lambda c=c, p=p: make_voice(client, c, p, args.budget)) for n, p, c in todo]
    elif args.step == "pictures":
        warn_missing_references([clip for _, _, clip in todo])
        jobs = [(n, lambda c=c, p=p: make_picture(client, c, p, args.budget)) for n, p, c in todo]
    else:
        warn_missing_references([clip for _, _, clip in todo])
        confirm_video_cost([clip for _, _, clip in todo], args.resolution, args.yes)
        jobs = [
            (n, lambda c=c, p=p: make_video(client, c, p, args.resolution, args.force, args.budget))
            for n, p, c in todo
        ]
    try:
        run_jobs(jobs)
    finally:
        print(f"Spent so far: ${total_spent():.2f} of ${args.budget:.2f}")


if __name__ == "__main__":
    main()
