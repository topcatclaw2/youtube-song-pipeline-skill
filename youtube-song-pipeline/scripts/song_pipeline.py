#!/usr/bin/env python3
"""Orchestrate YouTube download + vocal/accompaniment split.

Modes (chosen by the user):
- ``download``: download only.
- ``split``: download, then split into vocal and accompaniment stems.
- ``jianpu``: download, split, then transcribe the vocal stem into a
  numbered-notation （簡譜） draft with ``jianpu_transcribe.py`` (score
  Markdown, notes JSON, and an audition MIDI).

The source may also be a local media file, in which case the download step is
skipped (split/jianpu modes only).

This script does not download or separate anything itself. It calls the
youtube-downloader skill's ``download_video.py`` and the vocal-remover
skill's ``remove_vocals.py --mode split``, exchanging JSON manifests with
both so no filenames have to be guessed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print("+", " ".join(shlex.quote(part) for part in cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def find_helper(explicit: str | None, env_var: str, candidates: list[Path], label: str) -> Path:
    """Locate a sibling skill's helper script."""
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"{label} script not found: {path}")
        return path
    env_value = os.environ.get(env_var)
    if env_value:
        path = Path(env_value).expanduser().resolve()
        if not path.is_file():
            raise SystemExit(f"{label} script from ${env_var} not found: {path}")
        return path
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = "\n".join(f"  - {candidate}" for candidate in candidates)
    raise SystemExit(
        f"Could not find the {label} script. Searched:\n{searched}\n"
        f"Pass it explicitly or set ${env_var}."
    )


def helper_candidates() -> tuple[list[Path], list[Path]]:
    script_path = Path(__file__).resolve()
    # Works from either layout:
    #   youtube-song-pipeline-skill/youtube-song-pipeline/scripts/
    #   <repo>/.agents/skills/youtube-song-pipeline/scripts/
    # Sibling repos may sit next to this repo or next to the skill folder.
    roots = []
    for parent in script_path.parents[2:6]:
        if parent not in roots:
            roots.append(parent)
    home = Path.home()
    downloader_candidates = [
        root / "youtube-downloader-skill" / ".agents" / "skills"
        / "youtube-downloader" / "scripts" / "download_video.py"
        for root in roots
    ] + [
        home / ".codex" / "skills" / "youtube-downloader" / "scripts" / "download_video.py",
        home / ".agents" / "skills" / "youtube-downloader" / "scripts" / "download_video.py",
    ]
    splitter_candidates = [
        root / "Voice_Remover" / "vocal-remover" / "scripts" / "remove_vocals.py"
        for root in roots
    ] + [
        home / ".codex" / "skills" / "vocal-remover" / "scripts" / "remove_vocals.py",
        home / ".agents" / "skills" / "vocal-remover" / "scripts" / "remove_vocals.py",
    ]
    return downloader_candidates, splitter_candidates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="YouTube URL, or a local media file (split/jianpu modes)")
    parser.add_argument(
        "--mode",
        choices=("download", "split", "jianpu"),
        required=True,
        help="download: download only. split: download + split stems. "
        "jianpu: download + split + 簡譜 transcription draft.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Working/output directory (default: outputs)")
    parser.add_argument(
        "--download-kind",
        choices=("auto", "video", "audio"),
        default="auto",
        help="auto: video for download mode, audio for split/jianpu modes (default: auto)",
    )
    parser.add_argument("--quality", default="best", help="Video quality passed to the downloader (default: best)")
    parser.add_argument("--video-format", default="mp4", choices=("mp4", "webm", "mkv"), help="Video container (default: mp4)")
    parser.add_argument(
        "--audio-format",
        default="best",
        help="Audio format passed to the downloader; best keeps the source stream (default: best)",
    )
    parser.add_argument("--start-time", help="Clip start time passed to the downloader")
    parser.add_argument("--end-time", help="Clip end time passed to the downloader")
    parser.add_argument("--insecure", action="store_true", help="Pass --insecure to the downloader (only with explicit user authorization)")
    parser.add_argument("--model", default="htdemucs_ft", help="Demucs model passed to the splitter (default: htdemucs_ft)")
    parser.add_argument("--stem-format", choices=("wav", "mp3"), default="wav", help="Split stem format (default: wav)")
    parser.add_argument("--demucs-command", help="Custom Demucs command passed to the splitter")
    parser.add_argument("--ffmpeg-dir", help="FFmpeg directory passed to the splitter")
    parser.add_argument("--downloader-script", help="Path to youtube-downloader's download_video.py")
    parser.add_argument("--splitter-script", help="Path to vocal-remover's remove_vocals.py")
    parser.add_argument("--key", help="Override detected key for jianpu mode, e.g. C, G, Bb, Am")
    parser.add_argument("--tempo", type=float, help="Override detected tempo (BPM) for jianpu mode")
    parser.add_argument("--beats-per-measure", type=int, default=4, help="Time signature beats (default: 4)")
    parser.add_argument("--lyrics", type=Path,
                        help="Lyrics text file aligned under the score notes (jianpu mode)")
    parser.add_argument("--lyrics-search",
                        help='Search LRCLIB for full lyric text: "歌手 歌名"')
    parser.add_argument("--lyrics-url",
                        help="Lyrics page URL; text only, timing from Whisper")
    parser.add_argument("--whisper", action="store_true",
                        help="Run Whisper on the vocal stem for lyric timing "
                             "(jianpu mode; needs faster-whisper)")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--subdivision", type=int, default=None, choices=(1, 2, 4),
                        help="Rhythm grid per beat for jianpu mode (default: 4 with lyrics/Whisper, else 2)")
    parser.add_argument("--python", default=sys.executable, help="Python executable for helper scripts")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    pipeline_manifest_path = output_dir / "pipeline_manifest.json"
    if pipeline_manifest_path.exists():
        raise SystemExit(
            f"Refusing to overwrite a completed pipeline run: {pipeline_manifest_path}\n"
            "Choose a different --output-dir for a new run."
        )

    local_input = Path(args.source).expanduser()
    is_url = args.source.startswith(("http://", "https://"))
    if not is_url and not local_input.is_file():
        raise SystemExit(f"Source is neither a URL nor an existing local file: {args.source}")
    if not is_url and args.mode == "download":
        raise SystemExit("download mode needs a YouTube URL; a local file can only be split.")

    downloader_candidates, splitter_candidates = helper_candidates()
    # Resolve every helper up front so a missing splitter fails before a
    # long download starts.
    downloader_script = (
        find_helper(args.downloader_script, "YOUTUBE_DOWNLOADER_SCRIPT", downloader_candidates, "youtube-downloader")
        if is_url
        else None
    )
    splitter_script = (
        find_helper(args.splitter_script, "VOCAL_REMOVER_SCRIPT", splitter_candidates, "vocal-remover")
        if args.mode in ("split", "jianpu")
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {
        "mode": args.mode,
        "source_url": args.source if is_url else None,
        "local_input": None if is_url else str(local_input.resolve()),
        "title": None,
        "video_id": None,
        "source_file": None,
        "download_manifest": None,
        "vocals": None,
        "accompaniment": None,
        "split_manifest": None,
        "jianpu_md": None,
        "jianpu_svg": None,
        "jianpu_png": None,
        "jianpu_pdf": None,
        "jianpu_midi": None,
        "jianpu_notes_json": None,
        "key": None,
        "tempo_bpm": None,
        "status": None,
        "next_step": None,
    }

    # Step 1: obtain the source file.
    if is_url:
        download_kind = args.download_kind
        if download_kind == "auto":
            download_kind = "video" if args.mode == "download" else "audio"
        download_manifest_path = output_dir / "download_manifest.json"
        if download_manifest_path.is_file():
            download_manifest = read_json(download_manifest_path)
            source_file = Path(download_manifest.get("output_file") or "")
            if not source_file.is_file():
                raise SystemExit(
                    f"Existing download manifest points to a missing file: {source_file}\n"
                    "Remove the manifest or choose a different --output-dir."
                )
            print(f"Reusing completed download: {source_file}")
        else:
            cmd = [
                args.python,
                str(downloader_script),
                args.source,
                "--output",
                str(output_dir / "source"),
                "--manifest",
                str(download_manifest_path),
            ]
            if download_kind == "audio":
                cmd.extend(["--audio-only", "--audio-format", args.audio_format])
            else:
                cmd.extend(["--quality", args.quality, "--format", args.video_format])
            if args.start_time:
                cmd.extend(["--start-time", args.start_time])
            if args.end_time:
                cmd.extend(["--end-time", args.end_time])
            if args.insecure:
                cmd.append("--insecure")
            run(cmd)
            download_manifest = read_json(download_manifest_path)
            source_file = Path(download_manifest["output_file"])
        manifest["title"] = download_manifest.get("title")
        manifest["video_id"] = download_manifest.get("video_id")
        manifest["download_manifest"] = str(download_manifest_path)
    else:
        source_file = local_input.resolve()
        manifest["title"] = source_file.stem
    manifest["source_file"] = str(source_file)

    if args.mode == "download":
        manifest["status"] = "downloaded"
        write_json(pipeline_manifest_path, manifest)
        print(f"Downloaded: {source_file}")
        print(f"Pipeline manifest: {pipeline_manifest_path}")
        return 0

    # Step 2: split into vocal and accompaniment stems.
    separated_dir = output_dir / "separated"
    existing_split_manifests = sorted(separated_dir.glob("*_split_manifest.json")) if separated_dir.is_dir() else []
    if existing_split_manifests:
        split_manifest_path = existing_split_manifests[0]
        split_manifest = read_json(split_manifest_path)
        print(f"Reusing completed split: {split_manifest_path}")
    else:
        cmd = [
            args.python,
            str(splitter_script),
            str(source_file),
            "--mode",
            "split",
            "--output-dir",
            str(separated_dir),
            "--stem-format",
            args.stem_format,
            "--model",
            args.model,
        ]
        if args.demucs_command:
            cmd.extend(["--demucs-command", args.demucs_command])
        if args.ffmpeg_dir:
            cmd.extend(["--ffmpeg-dir", args.ffmpeg_dir])
        run(cmd)
        split_manifests = sorted(separated_dir.glob("*_split_manifest.json"))
        if not split_manifests:
            raise SystemExit(f"Split finished but no split manifest was found under {separated_dir}")
        split_manifest_path = split_manifests[0]
        split_manifest = read_json(split_manifest_path)

    manifest["vocals"] = split_manifest.get("vocals")
    manifest["accompaniment"] = split_manifest.get("accompaniment")
    manifest["split_manifest"] = str(split_manifest_path)

    if args.mode == "split":
        manifest["status"] = "split-complete"
        write_json(pipeline_manifest_path, manifest)
        print(f"Source: {source_file}")
        print(f"Vocals: {manifest['vocals']}")
        print(f"Accompaniment: {manifest['accompaniment']}")
        print(f"Pipeline manifest: {pipeline_manifest_path}")
        return 0

    # Step 3: transcribe the vocal stem into a 簡譜 draft.
    transcribe_script = Path(__file__).resolve().parent / "jianpu_transcribe.py"
    jianpu_dir = output_dir / "jianpu"
    existing_notes = sorted(jianpu_dir.glob("*_notes.json")) if jianpu_dir.is_dir() else []
    if existing_notes:
        notes_manifest = read_json(existing_notes[0])
        print(f"Reusing completed transcription: {existing_notes[0]}")
    else:
        cmd = [
            args.python,
            str(transcribe_script),
            str(manifest["vocals"]),
            "--accompaniment",
            str(manifest["accompaniment"]),
            "--output-dir",
            str(jianpu_dir),
            "--beats-per-measure",
            str(args.beats_per_measure),
        ]
        if args.subdivision:
            cmd.extend(["--subdivision", str(args.subdivision)])
        if manifest["title"]:
            cmd.extend(["--title", str(manifest["title"])])
        if args.key:
            cmd.extend(["--key", args.key])
        if args.tempo:
            cmd.extend(["--tempo", str(args.tempo)])
        if args.lyrics:
            cmd.extend(["--lyrics", str(args.lyrics.resolve())])
        if args.lyrics_url:
            cmd.extend(["--lyrics-url", args.lyrics_url])
        if args.lyrics_search:
            cmd.extend(["--lyrics-search", args.lyrics_search])
        if args.whisper:
            whisper_script = Path(__file__).with_name("whisper_lyrics.py")
            whisper_json = jianpu_dir / "whisper_words.json"
            if not whisper_json.exists():
                run([args.python, str(whisper_script), str(manifest["vocals"]),
                     "--output", str(whisper_json),
                     "--model", args.whisper_model,
                     "--language", args.language])
            cmd.extend(["--whisper-json", str(whisper_json)])
        run(cmd)
        notes_files = sorted(jianpu_dir.glob("*_notes.json"))
        if not notes_files:
            raise SystemExit(f"Transcription finished but no notes JSON was found under {jianpu_dir}")
        notes_manifest = read_json(notes_files[0])
    outputs = notes_manifest.get("outputs", {})
    manifest["jianpu_md"] = outputs.get("jianpu_md")
    manifest["jianpu_svg"] = outputs.get("jianpu_svg")
    manifest["jianpu_png"] = outputs.get("jianpu_png")
    manifest["jianpu_pdf"] = outputs.get("jianpu_pdf")
    manifest["jianpu_midi"] = outputs.get("midi")
    manifest["jianpu_notes_json"] = outputs.get("notes_json")
    manifest["key"] = notes_manifest.get("key")
    manifest["tempo_bpm"] = notes_manifest.get("tempo_bpm")
    manifest["status"] = "jianpu-draft-complete"
    manifest["next_step"] = "Review the 簡譜 draft against the original song and correct wrong/extra notes."
    write_json(pipeline_manifest_path, manifest)

    print(f"Source: {source_file}")
    print(f"Vocals: {manifest['vocals']}")
    print(f"Accompaniment: {manifest['accompaniment']}")
    print(f"簡譜草稿：{manifest['jianpu_md']}")
    if manifest.get("jianpu_svg"):
        print(f"簡譜圖：{manifest['jianpu_svg']}")
    print(f"試聽 MIDI：{manifest['jianpu_midi']}")
    print(f"Pipeline manifest: {pipeline_manifest_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode or 1)
