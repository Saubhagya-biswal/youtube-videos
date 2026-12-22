"""Stage 3: join clips, Hindi voiceover and burned-in subtitles into a 1080p MP4.

Expected files, named after each clip_id in the script JSON:
    video/act1_clip01.mp4    (or .mov / .webm / .mkv), or else
    images/act1_clip01.png   (or .jpg / .webp), animated with slow camera movement
    audio/act1_clip01.wav    (or .mp3 / .m4a / .ogg / .flac)

Usage:
    python assemble_video.py                            # script/full_script.json
    python assemble_video.py --script script/act1.json  # preview one act
    python assemble_video.py --music music/track.mp3    # add background music
    python assemble_video.py --check                    # only list missing files

Needs ffmpeg: on PATH, via `pip install imageio-ffmpeg`, or with --ffmpeg PATH.

Timing: each clip lasts duration_seconds. Longer video is trimmed; shorter video
holds its last frame. Voiceover that is slightly long is sped up (15% at most);
if it still does not fit, the clip is extended and a warning is printed, so speech
is never cut off.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
AUDIO_EXTENSIONS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")

WIDTH, HEIGHT, FPS = 1920, 1080, 30
SAMPLE_RATE = 48000
VOICE_DELAY = 0.2  # silence before the voice starts in each clip
VOICE_TAIL = 0.2  # silence after it ends
MAX_SPEEDUP = 1.15
SUBTITLE_MAX_CHARS = 48

# Camera moves for still pictures, used in turn. Each is (start, end) for the visible
# share of the picture, its horizontal position and its vertical position (0 to 1).
CAMERA_MOVES = [
    ((1.00, 0.86), (0.5, 0.5), (0.5, 0.4)),  # push in
    ((0.88, 0.88), (0.0, 1.0), (0.5, 0.5)),  # pan right
    ((0.86, 1.00), (0.5, 0.5), (0.4, 0.5)),  # pull out
    ((0.88, 0.88), (1.0, 0.0), (0.5, 0.5)),  # pan left
    ((0.96, 0.84), (0.3, 0.6), (0.6, 0.4)),  # drift in
]

SPEAKERS = ("नैरेटर", "चीकू", "गोलू", "मीमी", "रोबो-पप्पी", "एआई एजेंट")

ASS_HEADER = """\
[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,160,160,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def find_ffmpeg(explicit):
    if explicit:
        found = shutil.which(explicit)
        if not found:
            sys.exit(f"ffmpeg not found at {explicit}")
        return str(Path(found).resolve())
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).resolve())
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        sys.exit("ffmpeg not found. Install it, or run: pip install imageio-ffmpeg")


def run(command, cwd=None):
    result = subprocess.run(
        command, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        raise RuntimeError("ffmpeg failed:\n" + result.stderr[-2000:])
    return result


def audio_seconds(ffmpeg, path):
    """Measure audio length by decoding it (header values can be missing or wrong)."""
    result = run([ffmpeg, "-hide_banner", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"])
    times = re.findall(r"time=(\d+):(\d+):(\d+\.\d+)", result.stderr)
    if not times:
        raise RuntimeError(f"Could not measure the length of {path}")
    hours, minutes, seconds = times[-1]
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def has_audio(ffmpeg, path):
    # `ffmpeg -i` with no output always exits with an error, but lists the streams.
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    return re.search(r"Stream #0:\d+.*: Audio:", result.stderr) is not None


def find_media(folder, clip_id, extensions):
    for extension in extensions:
        path = folder / (clip_id + extension)
        if path.is_file():
            return path.resolve()
    return None


def split_evenly(words):
    """Halve a long line until it fits, preferring to break after a comma."""
    text = " ".join(words)
    if len(text) <= SUBTITLE_MAX_CHARS or len(words) < 2:
        return [text]

    def cost(i):
        left, right = " ".join(words[:i]), " ".join(words[i:])
        comma_bonus = 25 if left.endswith((",", "...")) else 0
        return abs(len(left) - len(right)) - comma_bonus

    best = min(range(1, len(words)), key=cost)
    return split_evenly(words[:best]) + split_evenly(words[best:])


def subtitle_chunks(narration):
    """Drop speaker labels and split the narration into short subtitle lines."""
    chunks = []
    for line in narration.splitlines():
        label, separator, text = line.partition(":")
        if separator and label.strip() in SPEAKERS:
            line = text
        for sentence in re.findall(r"[^।!?]+[।!?.]*", line):
            if sentence.strip():
                chunks += split_evenly(sentence.split())
    return chunks


def ass_time(seconds):
    centis = round(seconds * 100)
    return f"{centis // 360000}:{centis // 6000 % 60:02d}:{centis // 100 % 60:02d}.{centis % 100:02d}"


def write_subtitles(path, narration, start, speech_seconds, font):
    """Share the speech time between subtitle lines in proportion to their length."""
    chunks = subtitle_chunks(narration)
    total = sum(len(chunk) for chunk in chunks)
    events, elapsed = [], 0
    for chunk in chunks:
        begin = start + speech_seconds * elapsed / total
        elapsed += len(chunk)
        end = start + speech_seconds * elapsed / total
        events.append(f"Dialogue: 0,{ass_time(begin)},{ass_time(end)},Default,,0,0,0,,{chunk}")
    header = ASS_HEADER.format(width=WIDTH, height=HEIGHT, font=font)
    path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def plan_timing(planned_seconds, voice_seconds):
    """Return (clip length, voice speed-up) so the whole voiceover fits."""
    room = planned_seconds - VOICE_DELAY - VOICE_TAIL
    speed = min(max(voice_seconds / room, 1.0), MAX_SPEEDUP)
    needed = voice_seconds / speed + VOICE_DELAY + VOICE_TAIL
    frames = max(planned_seconds * FPS, math.ceil(round(needed * FPS, 3)))
    return frames / FPS, speed


def camera_filter(move, frames):
    """Animate a still picture. Unlike zoompan, perspective moves by part-pixels."""
    size, across, down = (f"({start}+({end}-{start})*on/{frames})" for start, end in move)
    left, top = f"W*(1-{size})*{across}", f"H*(1-{size})*{down}"
    right, bottom = f"{left}+W*{size}", f"{top}+H*{size}"
    return (
        f"perspective=x0='{left}':y0='{top}':x1='{right}':y1='{top}':"
        f"x2='{left}':y2='{bottom}':x3='{right}':y3='{bottom}':"
        "interpolation=cubic:sense=source:eval=frame"
    )


def render_clip(ffmpeg, clip, move, video, voice, work, args):
    """Render one clip with its voice and subtitles. Returns its length in seconds."""
    clip_id = clip["clip_id"]
    planned = clip["duration_seconds"]
    voice_seconds = audio_seconds(ffmpeg, voice)
    length, speed = plan_timing(planned, voice_seconds)
    if length > planned:
        print(f"  warning: {clip_id} voiceover is too long; clip extended {planned}s -> {length:.1f}s")

    write_subtitles(
        work / f"{clip_id}.ass", clip["narration_hindi"], VOICE_DELAY, voice_seconds / speed, args.font
    )

    is_picture = video.suffix.lower() in IMAGE_EXTENSIONS
    if is_picture:
        # Repeat the picture after scaling, so it is loaded and scaled only once.
        repeat = f"loop=loop=-1:size=1,setpts=N/{FPS}/TB,fps={FPS},"
        motion = repeat + camera_filter(move, round(length * FPS))
    else:
        motion = f"fps={FPS},tpad=stop_mode=clone:stop_duration={length}"

    stereo = f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo"
    filters = [
        f"[0:v]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},setsar=1,{motion},"
        f"subtitles={clip_id}.ass,format=yuv420p[v]",
        f"[1:a]{stereo},atempo={speed:.5f},adelay={int(VOICE_DELAY * 1000)}:all=1,apad[voice]",
    ]
    if not is_picture and args.clip_audio > 0 and has_audio(ffmpeg, video):
        filters.append(f"[0:a:0]{stereo},volume={args.clip_audio},apad[ambient]")
        filters.append("[voice][ambient]amix=inputs=2:normalize=0[a]")
    else:
        filters.append("[voice]anull[a]")

    # PCM audio keeps every segment sample-exact, so joins never drift or click.
    run(
        [
            ffmpeg, "-y", "-hide_banner", "-i", str(video), "-i", str(voice),
            "-filter_complex", ";".join(filters), "-map", "[v]", "-map", "[a]",
            "-t", f"{length:.6f}",
            "-c:v", "libx264", "-preset", args.preset, "-crf", "18", "-r", str(FPS),
            "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), f"{clip_id}.mkv",
        ],
        cwd=work,  # lets the subtitles filter use a plain filename on Windows
    )
    return length


def join_clips(ffmpeg, clip_ids, total_seconds, work, output, music, music_volume):
    listing = "".join(f"file '{clip_id}.mkv'\n" for clip_id in clip_ids)
    (work / "clips.txt").write_text(listing, encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    loudness = f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample={SAMPLE_RATE}[a]"
    if music:
        music_input = ["-stream_loop", "-1", "-i", str(music.resolve())]
        audio = (
            f"[1:a]aresample={SAMPLE_RATE},aformat=channel_layouts=stereo,"
            f"volume={music_volume},afade=t=in:d=2,"
            f"afade=t=out:st={max(total_seconds - 4, 0):.3f}:d=4[music];"
            f"[0:a][music]amix=inputs=2:duration=first:normalize=0,{loudness}"
        )
    else:
        music_input = []
        audio = f"[0:a]{loudness}"
    run(
        [
            ffmpeg, "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", "clips.txt",
            *music_input, "-filter_complex", audio, "-map", "0:v", "-map", "[a]",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(output),
        ],
        cwd=work,
    )


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Assemble the Mission 2027 video.")
    parser.add_argument("--script", type=Path, default=ROOT / "script" / "full_script.json")
    parser.add_argument("--video-dir", type=Path, default=ROOT / "video")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "images")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "audio")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "mission2027.mp4")
    parser.add_argument("--font", default="Nirmala UI", help="installed font with Devanagari")
    parser.add_argument(
        "--clip-audio", type=float, default=0.25,
        help="volume of the video clips' own sound, 0 to mute (default 0.25)",
    )
    parser.add_argument("--music", type=Path, help="background music, looped to fit")
    parser.add_argument("--music-volume", type=float, default=0.12, help="default 0.12")
    parser.add_argument("--preset", default="medium", help="x264 preset; 'veryfast' for previews")
    parser.add_argument("--ffmpeg", help="path to the ffmpeg program")
    parser.add_argument("--check", action="store_true", help="only check that all files exist")
    args = parser.parse_args()

    if not args.script.is_file():
        sys.exit(f"Script not found: {args.script}")
    if args.music and not args.music.is_file():
        sys.exit(f"Music not found: {args.music}")
    clips = json.loads(args.script.read_text(encoding="utf-8"))

    media, missing = {}, []
    for clip in clips:
        clip_id = clip["clip_id"]
        video = find_media(args.video_dir, clip_id, VIDEO_EXTENSIONS) or find_media(
            args.image_dir, clip_id, IMAGE_EXTENSIONS
        )
        voice = find_media(args.audio_dir, clip_id, AUDIO_EXTENSIONS)
        media[clip_id] = (video, voice)
        if not video:
            missing.append(f"picture or video {clip_id}")
        if not voice:
            missing.append(f"audio {clip_id}")
    if missing:
        sys.exit(f"{len(missing)} files missing:\n  " + "\n  ".join(missing))
    print(f"All {len(clips)} clips have a picture or video, and audio.")
    if args.check:
        return

    ffmpeg = find_ffmpeg(args.ffmpeg)
    output = args.output.resolve()
    with tempfile.TemporaryDirectory(prefix="mission2027_") as folder:
        work = Path(folder)
        total = 0
        try:
            for number, clip in enumerate(clips, start=1):
                print(f"[{number}/{len(clips)}] {clip['clip_id']}")
                move = CAMERA_MOVES[number % len(CAMERA_MOVES)]
                total += render_clip(ffmpeg, clip, move, *media[clip["clip_id"]], work, args)
            print("Joining clips...")
            join_clips(
                ffmpeg, [clip["clip_id"] for clip in clips], total, work, output,
                args.music, args.music_volume,
            )
        except RuntimeError as exc:
            sys.exit(f"Stopped: {exc}")
    print(f"Done: {output} ({int(total // 60)}:{total % 60:04.1f})")


if __name__ == "__main__":
    main()
