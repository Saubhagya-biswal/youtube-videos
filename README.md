# मिशन 2027: AI story video pipeline

Makes a 10-minute animated Hindi story video that explains AI Agents and RAG.
Gemini creates the voices and pictures; ffmpeg adds camera movement, subtitles and
music, and joins everything into one 1080p MP4.

## Setup

You need Python 3 and a Gemini API key with billing turned on (pictures and video
have no free tier).

```powershell
pip install -U google-genai pydantic imageio-ffmpeg
```

Create a file named `.env` in this folder:

```
GEMINI_API_KEY=your-key-here
```

Never share or upload `.env`. It is already listed in `.gitignore`.

Subtitles use the Nirmala UI font, which comes with Windows. On another system, pass
`--font` with an installed font that supports Devanagari.

## Make the video

Run these in order from this folder:

```powershell
python generate_script.py
python generate_media.py characters
python generate_media.py voice
python generate_media.py pictures
python assemble_video.py --music music.mp3 --music-volume 0.05
```

| Step | Result |
|---|---|
| `generate_script.py` | Writes any missing acts, then merges all six into `script/full_script.json` |
| `generate_media.py characters` | One reference picture per character. Check these first: every scene copies them |
| `generate_media.py voice` | `audio/<clip_id>.wav` |
| `generate_media.py pictures` | `images/<clip_id>.png` |
| `assemble_video.py` | `output/mission2027.mp4`, in about 10 minutes |

Existing files are skipped, so a stopped run can be repeated without paying twice.

## Useful commands

```powershell
# Preview one act
python assemble_video.py --script script/act1.json --output output/act1_preview.mp4

# Remake one picture or voice
python generate_media.py pictures --clips act1_clip06 --force
python generate_media.py voice --clips act1_clip06 --force

# Make one real AI video clip (paid; shows the cost and asks first)
python generate_media.py video --clips act1_clip07

# List missing files
python assemble_video.py --check
```

If `video/<clip_id>.mp4` exists, it is used instead of that clip's picture.

## Change the story

1. Edit `narration_hindi` or `visual_prompt_en` in `script/act1.json` to `act6.json`.
2. Run `python generate_script.py` to check the acts and update `full_script.json`.
3. Remake the changed clips with `--clips ... --force`, then assemble again.

Rules for the narration:

- Start every line with a speaker label: `नैरेटर`, `चीकू`, `गोलू`, `मीमी`,
  `रोबो-पप्पी` or `एआई एजेंट`.
- Use at most two speakers in a clip.
- Write numbers and English terms in Devanagari (`दो हज़ार सत्ताईस`, `रैग`).

Character descriptions are in `CHARACTERS` in `generate_script.py`. The same text is
stored in every scene's prompt, so change it in both places. Voices are in `VOICES` in
`generate_media.py`.

## Cost

Every request is recorded in `spend.json`. A request that could take the project's
total over the budget is not sent. The default is $6; change it with `--budget`.

| Item | Approximate cost (December 2026) |
|---|---|
| One picture | $0.06 |
| One voice clip | less than $0.01 |
| One second of 720p AI video | $0.07 |

This film cost about $5.21, including redone pictures and the thumbnail. These are the
script's own estimates; Google's billing page has the real amount. Run only one
`generate_media.py` at a time, because parallel runs could miscount the budget.

## Files

| Path | Contents |
|---|---|
| `script/` | The script, one JSON file per act plus the merged version |
| `characters/` | Character reference pictures |
| `audio/`, `images/`, `video/` | Files for each clip |
| `output/mission2027_music.mp4` | Final film, the version for YouTube |
| `output/thumbnail.jpg` | YouTube thumbnail |
| `spend.json` | Spending record |

`mission2027_music.mp4` was mixed separately: the music's silent start and end were
trimmed so that it repeats without gaps. `assemble_video.py` does not trim them, so
trim a track yourself first if it has silence at the ends.

## Problems

| Message | What to do |
|---|---|
| `No API key` | Add your key to `.env` |
| `prohibited_content` | The safety filter rejected the scene. Reword its `visual_prompt_en` and run again |
| `Budget stop` | The limit was reached. Raise `--budget` only if you accept the extra cost |
| `voiceover is too long` | The clip is extended to fit. Shorten the narration to avoid it |
| `ffmpeg not found` | Run `pip install imageio-ffmpeg` |

## Music licence

The music comes from the YouTube Audio Library (no attribution required). It may be
used inside videos, but the music file must not be shared on its own, so don't
upload `music.mp3` with this project.
