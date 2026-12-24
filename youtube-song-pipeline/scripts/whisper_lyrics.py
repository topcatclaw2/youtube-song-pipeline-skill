#!/usr/bin/env python3
"""Transcribe a vocal stem with faster-whisper, keeping word timestamps.

The word timings are the timing reference for lyric alignment: web or
user-provided lyric text supplies the correct characters, Whisper
supplies when each character was sung. Output JSON:
{"segments": [...], "words": [{"word", "start", "end", "prob"}]}

Requires faster-whisper (pip install faster-whisper). The model is
downloaded on first use into --model-dir.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocals", type=Path, help="Vocal stem WAV")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON")
    parser.add_argument("--model", default="small",
                        help="Whisper model: tiny/base/small/medium/large-v3-turbo")
    parser.add_argument("--model-dir", type=Path, default=Path(".models"))
    parser.add_argument("--language", default="zh")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.vocals.is_file():
        raise SystemExit(f"Vocal stem not found: {args.vocals}")
    if args.output.exists() and not args.force:
        raise SystemExit(f"Refusing to overwrite: {args.output} (use --force)")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise SystemExit("faster-whisper is not installed; "
                         "run: pip install faster-whisper")

    # Load WAV ourselves and pass samples: faster-whisper's file decoder
    # depends on a PyAV version that may not match the installed one.
    import wave

    import numpy as np

    with wave.open(str(args.vocals), "rb") as wf:
        sr, ch, width, frames = (wf.getframerate(), wf.getnchannels(),
                                 wf.getsampwidth(), wf.getnframes())
        raw = wf.readframes(frames)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:  # 24-bit
        data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        audio = (data[:, 0].astype(np.int32) | (data[:, 1].astype(np.int32) << 8)
                 | (data[:, 2].astype(np.int32) << 16))
        audio = np.where(audio >= 2 ** 23, audio - 2 ** 24, audio) / 2 ** 23
    else:
        audio = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(2 ** (8 * width - 1))
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        n = int(len(audio) * 16000 / sr)
        audio = np.interp(np.linspace(0, len(audio) - 1, n),
                          np.arange(len(audio)), audio).astype(np.float32)

    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         download_root=str(args.model_dir))
    prompt = "以下是繁體中文歌詞。" if args.language == "zh" else None
    segments, _info = model.transcribe(
        audio, language=args.language, word_timestamps=True,
        initial_prompt=prompt, vad_filter=False, beam_size=5)
    words, segs = [], []
    for seg in segments:
        segs.append({"start": seg.start, "end": seg.end, "text": seg.text})
        for w in seg.words or []:
            words.append({"word": w.word, "start": w.start, "end": w.end,
                          "prob": w.probability})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"model": args.model, "language": args.language,
         "segments": segs, "words": words}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"Whisper ({args.model}): {len(segs)} segments, {len(words)} words -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
