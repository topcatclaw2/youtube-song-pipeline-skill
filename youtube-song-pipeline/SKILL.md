---
name: youtube-song-pipeline
description: From a YouTube URL (or local media file), download only, download and split into vocal/accompaniment stems, or transcribe the vocal stem into a numbered-notation （簡譜） draft, by orchestrating the youtube-downloader and vocal-remover skills. Use when the user gives a song URL and wants any of those outcomes.
---

# YouTube Song Pipeline

This skill orchestrates two sibling skills; it does not download or separate audio itself:

- **youtube-downloader** (`download_video.py`): downloads the video/audio and writes a JSON manifest.
- **vocal-remover** (`remove_vocals.py --mode split`): splits the source into vocal and accompaniment stems with a JSON manifest.

## First: let the user choose the mode

When the user provides a YouTube URL without stating the outcome, ask which mode they want before running anything:

1. **只下載** (`--mode download`) — download the video (or audio) and stop.
2. **下載＋拆分** (`--mode split`) — download, then split into vocal and accompaniment stems.
3. **下載＋拆分＋簡譜** (`--mode jianpu`) — download, split, then transcribe the vocal stem into a 簡譜 draft (score Markdown, notes JSON, audition MIDI). Always present it as a draft to check against the original, never as a finished score.

If the user already stated the outcome, do not ask again. A local media file can be given instead of a URL for split/jianpu modes; the download step is then skipped.

## Workflow

1. Confirm the mode, the URL/file, and the output directory. Never overwrite a completed run; the helper refuses when `pipeline_manifest.json` already exists in the output directory, so pick a new directory per song/run.
2. Run the bundled helper [scripts/song_pipeline.py](scripts/song_pipeline.py). It locates the sibling helpers next to this repo (`../youtube-downloader-skill/...` and `../Voice_Remover/...`), in `~/.codex/skills` or `~/.agents/skills`, or via `--downloader-script` / `--splitter-script` / the `YOUTUBE_DOWNLOADER_SCRIPT` and `VOCAL_REMOVER_SCRIPT` environment variables. It resolves both helpers before downloading, so a missing splitter fails early instead of after a long download.
3. Defaults worth knowing:
   - Download mode fetches video (`--download-kind auto`); split/jianpu modes fetch audio only, keeping the source audio stream (`--audio-format best`) so Demucs does not receive a lossy MP3 re-encode. Use `--download-kind video` when the user also wants to keep the MV.
   - Split stems are WAV by default for later analysis; `--stem-format mp3` only for listening copies.
   - `--start-time` / `--end-time` pass a clip range to the downloader, useful for testing on a chorus before processing a full song.
   - `--model htdemucs` trades separation quality for speed; default is `htdemucs_ft`.
4. The run is resumable: if a previous run downloaded but failed during splitting, rerunning with the same output directory reuses the download (and a completed split) instead of starting over.
5. Verify and report from `pipeline_manifest.json`: mode, title, source file, vocal/accompaniment paths, and status (`downloaded`, `split-complete`, or `jianpu-draft-complete`). Report material caveats such as residual harmony in the vocal stem.
6. 簡譜 transcription (`scripts/jianpu_transcribe.py`, numpy only) tracks pitch with YIN on the vocal stem, estimates tempo/beat phase and key from the accompaniment, quantizes rhythm to a beat grid (sixteenth notes when lyrics/Whisper timing are used, eighth notes for melody-only), and renders standard 簡譜 notation (SVG/PNG), text notation, and MIDI. Key detection can confuse closely related keys (e.g. G major vs D major); the notes JSON lists the top key candidates, and `--key` / `--tempo` override detection when the user knows them. Slow songs with eighth-note accompaniment can be detected at double tempo; a correction step halves the tempo when the half-tempo lag autocorrelates at least as well and melody notes are fragmented, and records it as `tempo_correction` in the notes JSON. `--subdivision 2` gives the cleaner eighth-note score when lyric completeness matters less. Key estimation also anchors on accompaniment bass roots (40-250 Hz) and phrase-final melody notes, so pentatonic songs are not misread as their dominant key; a global pitch-offset correction (confidence-weighted fractional histogram, applied when |offset| >= 0.08 semitones, recorded as `pitch_offset_semitones`) compensates recordings that sit a fraction of a semitone flat/sharp. Fragment cleaning is deliberately loose: it drops only one-grid-unit notes that both jump more than 7 semitones from both neighbours and sit isolated by a rest gap, plus intro bleed before the first sung word (near-pitch and syllable-carrying ornaments are kept; `--clean-jump` tunes the threshold; counts land in the notes JSON `cleaning` field; one-grid ornaments carrying no syllable are absorbed into an adjacent near-pitch note, counted as `ornament_merged`; one-grid passing tones between adjacent neighbours at most 3 semitones apart are absorbed the same way), and the SVG renderer packs measures into lines by density so dense sixteenth-note passages stay readable. The score image also carries phrase slurs (split at rests of a beat or more), triplet brackets for three evenly spaced onsets in one beat (`^3` in the text notation), repeat annotations for exact repeated measure blocks (labelled, never rewritten into repeat barlines), and an A4 PDF copy beside the SVG/PNG. The first note starts the score (absolute downbeat position in an excerpt is not reliable).

## Helper reference

```text
python scripts/song_pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" --mode download --output-dir outputs/song1
python scripts/song_pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" --mode split --output-dir outputs/song1
python scripts/song_pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" --mode jianpu --output-dir outputs/song1
python scripts/song_pipeline.py "local_mv.mp4" --mode split --output-dir outputs/song1
python scripts/song_pipeline.py "https://www.youtube.com/watch?v=VIDEO_ID" --mode split --download-kind video --quality 1080p --output-dir outputs/song1
```

Output layout per run:

```text
outputs/song1/
├── source/                    # downloaded file
├── download_manifest.json
├── separated/
│   ├── <name>_vocals.wav
│   ├── <name>_accompaniment.wav
│   └── <name>_split_manifest.json
├── jianpu/                    # jianpu mode only
│   ├── <name>_vocals_jianpu.md
│   ├── <name>_vocals_notes.json
│   └── <name>_vocals_melody.mid
└── pipeline_manifest.json
```

## Quality and safety

- Separation is model-based; harmonies and backing vocals usually stay in the vocal stem, and reverb can bleed into either stem. Do not claim studio-quality isolation.
- Dependencies (yt-dlp, FFmpeg, Demucs, model weights) belong to the sibling skills. If one is missing, tell the user what is missing and ask before installing packages or downloading model weights.
- `--insecure` is passed to the downloader only with the user's explicit authorization.
- Only process content the user owns or is authorized to use, and respect YouTube's terms, copyright, and local law.

Lyrics placement uses a combo method because versions differ (live
arrangements, repeats, ad-libs): lyric *text* supplies the correct
characters, Whisper word timestamps on the vocal stem supply *when*
each character was sung, and characters are placed on the nearest note
onset. Search for the song's lyrics first: `--lyrics-search "歌手 歌名"`
queries LRCLIB (free lyrics API; entries usually include repeated
sections, i.e. the full version) and uses plain text only. Fall back
to `--lyrics-url <url>` for a lyrics page (text only; page timing is
never used) or save user-provided text and pass
`--lyrics <file>`; add `--whisper` so timing is checked against the
actual performance. Characters Whisper never heard are reported as
unplaced (likely a version difference), not forced in. If no lyric
text is found anywhere, `--whisper` alone uses Whisper's own words.
Whisper onsets also split merged same-pitch notes back into one note
per syllable. The sixteenth grid (`--subdivision 4`) is the default whenever
lyrics/Whisper timing are used (user preference: lyric completeness
first); it gives lyrics much more room and higher placement, at the
cost of a busier score. `--subdivision 2` reads cleaner when asked. Without either lyric
source, deliver the score without a lyric row. Attribute the
lyric source; lyrics are for the user's personal transcription.
