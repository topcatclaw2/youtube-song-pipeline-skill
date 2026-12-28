#!/usr/bin/env python3
"""Transcribe a separated vocal (or lead) stem into numbered notation （簡譜）.

Pipeline:
1. YIN pitch tracking on the vocal/lead stem (monophonic main melody).
2. Tempo + beat phase from the accompaniment stem (spectral-flux onset
   envelope + autocorrelation); falls back to the vocal stem.
3. Key detection from accompaniment chroma + melody pitch-class histogram
   (Krumhansl-Schmuckler profiles).
4. Note segmentation, rhythm quantization to a beat grid, and rendering as
   簡譜 text/Markdown, a standard-notation SVG score image (plus PNG
   when ffmpeg is available), a notes JSON, and a MIDI file.

The result is a transcription *draft*: ornaments, vibrato and separation
bleed can still produce wrong or extra notes. ``--key`` and ``--tempo``
override the automatic analysis when the user knows them.

Only numpy is required. Input must be WAV (the split step already produces
WAV stems); other formats should be converted first.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import subprocess
import struct
import sys
import wave
from pathlib import Path

import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
# pitch-class offset from tonic -> (degree, accidental)
DEGREE_MAP = {
    0: (1, ""), 1: (1, "#"), 2: (2, ""), 3: (2, "#"), 4: (3, ""), 5: (4, ""),
    6: (4, "#"), 7: (5, ""), 8: (5, "#"), 9: (6, ""), 10: (6, "#"), 11: (7, ""),
}


# ---------------------------------------------------------------- audio I/O
def load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        channels, width, sr, frames = (
            wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes(),
        )
        raw = wf.readframes(frames)
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        triplets = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        values = np.where(values >= (1 << 23), values - (1 << 24), values)
        data = values.astype(np.float64) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64) / float(1 << 31)
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, sr


# ------------------------------------------------------------- pitch (YIN)
def yin_track(x: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 1200.0,
              frame_len: int = 2048, hop: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (times, midi_float_or_nan, confidence) per hop."""
    tau_min = max(2, int(sr / fmax))
    tau_max = min(frame_len - 2, int(sr / fmin))
    n_frames = max(0, (len(x) - frame_len) // hop + 1)
    times = np.arange(n_frames) * hop / sr
    midi = np.full(n_frames, np.nan)
    conf = np.zeros(n_frames)
    # adaptive silence gate from frame RMS distribution
    rms_all = np.array([
        np.sqrt(np.mean(x[i * hop:i * hop + frame_len] ** 2) + 1e-12)
        for i in range(n_frames)
    ]) if n_frames else np.array([])
    gate = max(0.002, float(np.percentile(rms_all, 90)) * 0.04) if n_frames else 0.002
    fft_size = 1 << int(np.ceil(np.log2(frame_len * 2)))
    for i in range(n_frames):
        frame = x[i * hop:i * hop + frame_len]
        if rms_all[i] < gate:
            continue
        frame = frame - frame.mean()
        spectrum = np.fft.rfft(frame, fft_size)
        autocorr = np.fft.irfft(spectrum * np.conj(spectrum), fft_size)[:tau_max + 1]
        energy = np.cumsum(frame ** 2)
        # difference function d(tau) ~= E_head + E_tail - 2*r(tau)
        head = energy[frame_len - 1 - np.arange(tau_max + 1)]
        tail = energy[-1] - np.concatenate(([0.0], energy[:tau_max]))
        diff = np.maximum(head + tail - 2 * autocorr, 0.0)
        diff[0] = 0.0
        # cumulative mean normalized difference
        cmnd = np.ones(tau_max + 1)
        running = np.cumsum(diff[1:])
        cmnd[1:] = diff[1:] * np.arange(1, tau_max + 1) / np.maximum(running, 1e-12)
        # first dip below threshold, else global minimum
        tau = None
        for t in range(tau_min, tau_max):
            if cmnd[t] < 0.15:
                while t + 1 <= tau_max and cmnd[t + 1] < cmnd[t]:
                    t += 1
                tau = t
                break
        if tau is None:
            tau = int(np.argmin(cmnd[tau_min:tau_max + 1])) + tau_min
            if cmnd[tau] > 0.35:
                continue
        # parabolic interpolation
        if 0 < tau < tau_max:
            a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
            denom = a - 2 * b + c
            shift = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
        else:
            shift = 0.0
        freq = sr / (tau + shift)
        if fmin <= freq <= fmax:
            midi[i] = 69 + 12 * math.log2(freq / 440.0)
            conf[i] = float(np.clip(1.0 - cmnd[tau], 0.0, 1.0))
    return times, midi, conf


def clean_track(midi: np.ndarray) -> np.ndarray:
    """Median-filter and fix isolated octave jumps."""
    out = midi.copy()
    n = len(out)
    for i in range(n):
        window = out[max(0, i - 2):i + 3]
        voiced = window[~np.isnan(window)]
        if not np.isnan(out[i]) and len(voiced) >= 3:
            out[i] = np.median(voiced)
    for i in range(1, n - 1):
        if np.isnan(out[i]) or np.isnan(out[i - 1]) or np.isnan(out[i + 1]):
            continue
        neighbours = (out[i - 1] + out[i + 1]) / 2
        for shift in (-12, 12):
            if abs(out[i] + shift - neighbours) < abs(out[i] - neighbours) - 6:
                out[i] += shift
                break
    return out


def estimate_pitch_offset(midi: np.ndarray, conf: np.ndarray) -> float:
    """Global tuning offset in semitones (e.g. old recordings a fraction
    of a semitone flat). Peak of the confidence-weighted fractional-part
    histogram of voiced frames; benchmark 2026-12-28: Teresa Teng track
    sits -0.31 semitones, causing 26/193 notes to round a semitone low.
    """
    voiced = ~np.isnan(midi)
    if voiced.sum() < 50:
        return 0.0
    frac = midi[voiced] - np.round(midi[voiced])
    hist, edges = np.histogram(frac, bins=50, range=(-0.5, 0.5),
                               weights=conf[voiced])
    kernel = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
    smooth = np.convolve(np.concatenate([hist[-2:], hist, hist[:2]]),
                         kernel, "valid")
    peak = int(np.argmax(smooth))
    return float((edges[peak] + edges[peak + 1]) / 2)


def segment_notes(times: np.ndarray, midi: np.ndarray, hop_sec: float,
                  min_note_sec: float) -> list[dict]:
    """Group frames into notes of constant rounded pitch."""
    rounded = np.where(np.isnan(midi), -1, np.round(midi)).astype(int)
    runs: list[list] = []  # [pitch, start_idx, end_idx_exclusive]
    for i, pitch in enumerate(rounded):
        if runs and runs[-1][0] == pitch:
            runs[-1][2] = i + 1
        else:
            runs.append([pitch, i, i + 1])
    # merge same-pitch runs across short gaps (breath/consonant dips)
    merged: list[list] = []
    for run in runs:
        if (merged and run[0] == -1 and len(merged) >= 1
                and (run[2] - run[1]) * hop_sec <= 0.09):
            merged.append(run)  # keep tentatively; resolved below
        elif (len(merged) >= 2 and merged[-1][0] == -1
              and merged[-2][0] == run[0] and run[0] != -1
              and (merged[-1][2] - merged[-1][1]) * hop_sec <= 0.09):
            merged[-2][2] = run[2]
            merged.pop()
        else:
            merged.append(run)
    notes = []
    for pitch, start, end in merged:
        if pitch == -1:
            continue
        duration = (end - start) * hop_sec
        if duration < min_note_sec:
            continue
        segment = midi[start:end]
        notes.append({
            "midi": int(pitch),
            "start": float(times[start]),
            "end": float(times[start] + duration),
            "median_midi": float(np.nanmedian(segment)),
        })
    # merge adjacent same-pitch notes separated by tiny gaps
    compact: list[dict] = []
    for note in notes:
        if compact and compact[-1]["midi"] == note["midi"] and note["start"] - compact[-1]["end"] <= 0.12:
            compact[-1]["end"] = note["end"]
        else:
            compact.append(note)
    return compact


# ------------------------------------------------------- tempo / key analysis
def onset_envelope(x: np.ndarray, sr: int, hop: int = 512, frame_len: int = 2048) -> np.ndarray:
    window = np.hanning(frame_len)
    n_frames = max(0, (len(x) - frame_len) // hop + 1)
    mags = np.empty((n_frames, frame_len // 2 + 1))
    for i in range(n_frames):
        mags[i] = np.abs(np.fft.rfft(x[i * hop:i * hop + frame_len] * window))
    flux = np.sum(np.maximum(np.diff(mags, axis=0), 0.0), axis=1)
    flux = np.concatenate(([0.0], flux))
    if flux.max() > 0:
        flux = flux / flux.max()
    return flux


def estimate_tempo(x: np.ndarray, sr: int, hop: int = 512) -> tuple[float, float]:
    """Return (bpm, first_beat_time_seconds)."""
    env = onset_envelope(x, sr, hop)
    if len(env) < 16 or env.max() == 0:
        return 100.0, 0.0
    env = env - env.mean()
    corr = np.correlate(env, env, mode="full")[len(env) - 1:]
    frames_per_sec = sr / hop
    best_bpm, best_score = 100.0, -1e18
    for bpm in np.arange(40.0, 200.5, 0.5):
        lag = frames_per_sec * 60.0 / bpm
        lo, hi = int(math.floor(lag)), int(math.ceil(lag))
        if hi >= len(corr):
            continue
        value = corr[lo] + (corr[hi] - corr[lo]) * (lag - lo)
        # gentle prior favouring common pop tempos, penalising double/half
        prior = math.exp(-0.5 * ((math.log2(bpm / 92.0)) / 0.85) ** 2)
        score = value * (0.55 + 0.45 * prior)
        if score > best_score:
            best_bpm, best_score = float(bpm), float(score)
    return best_bpm, beat_phase(x, sr, best_bpm, hop)


def beat_phase(x: np.ndarray, sr: int, bpm: float, hop: int = 512) -> float:
    """Offset of the first beat within one beat period, in seconds."""
    env = onset_envelope(x, sr, hop)
    frames_per_sec = sr / hop
    beat_frames = frames_per_sec * 60.0 / bpm
    best_phase, best_energy = 0.0, -1.0
    for phase in np.linspace(0, beat_frames, 48, endpoint=False):
        idx = np.arange(phase, len(env), beat_frames).astype(int)
        energy = float(env[idx].sum())
        if energy > best_energy:
            best_phase, best_energy = float(phase), energy
    # Spectral flux peaks when an onset reaches the middle of the analysis
    # window, i.e. roughly 2/3 frame before the onset itself; shift the
    # phase back so it lands on the beat rather than just before it.
    phase_seconds = best_phase / frames_per_sec + (2048 * 2 / 3) / sr
    return phase_seconds % (60.0 / bpm)


def tempo_autocorr(x: np.ndarray, sr: int, bpm: float, hop: int = 512) -> float:
    """Normalised onset-envelope autocorrelation at the given tempo's lag."""
    env = onset_envelope(x, sr, hop)
    if len(env) < 16:
        return 0.0
    env = env - env.mean()
    corr = np.correlate(env, env, mode="full")[len(env) - 1:]
    if corr[0] <= 0:
        return 0.0
    lag = (sr / hop) * 60.0 / bpm
    lo, hi = int(math.floor(lag)), int(math.ceil(lag))
    if hi >= len(corr):
        return 0.0
    return float((corr[lo] + (corr[hi] - corr[lo]) * (lag - lo)) / corr[0])


def correct_tempo_octave(x: np.ndarray, sr: int, bpm: float,
                         notes: list[dict], hop: int = 512) -> tuple[float, str | None]:
    """Fix double-time tempo errors on slow songs.

    A ballad with eighth-note accompaniment (e.g. piano arpeggios) often
    autocorrelates just as strongly at double tempo. Halve the tempo when
    all of these hold: the detected tempo is fast, the half-tempo lag
    autocorrelates at least as well, and the melody notes are fragmented
    (median duration well under one beat at the detected tempo).
    """
    if bpm <= 115 or not notes:
        return bpm, None
    median_dur = float(np.median([n["end"] - n["start"] for n in notes]))
    if median_dur >= 0.6 * (60.0 / bpm):
        return bpm, None
    full = tempo_autocorr(x, sr, bpm, hop)
    half = tempo_autocorr(x, sr, bpm / 2, hop)
    if half >= 0.98 * full:
        return bpm / 2, f"double-time corrected {bpm:.1f} -> {bpm / 2:.1f} BPM"
    return bpm, None


def refine_beat_phase(notes: list[dict], bpm: float, phase: float,
                      subdivision: int) -> float:
    """Nudge the beat phase so melody onsets land on the rhythm grid.

    Accompaniment-only phase estimates can sit a fraction of a beat off;
    sung onsets are usually on the grid, so they are the better anchor.
    """
    beat = 60.0 / bpm
    grid = beat / subdivision
    best_delta, best_score = 0.0, -1e18
    for delta in np.arange(-beat / 2, beat / 2, 0.004):
        candidate = phase + delta
        score = 0.0
        for note in notes:
            offset = (note["start"] - candidate) % grid
            distance = min(offset, grid - offset)
            weight = min(note["end"] - note["start"], 1.0)
            score += weight * math.exp(-(distance ** 2) / (2 * 0.035 ** 2))
        score += 0.35 * math.exp(-(delta ** 2) / (2 * 0.12 ** 2))  # prior
        if score > best_score:
            best_delta, best_score = float(delta), score
    return (phase + best_delta) % beat


def estimate_downbeat(x: np.ndarray, sr: int, bpm: float, phase: float,
                      beats_per_measure: int, hop: int = 512) -> float:
    """Pick which beat is the downbeat by onset energy (chord changes etc.)."""
    env = onset_envelope(x, sr, hop)
    frames_per_sec = sr / hop
    beat = 60.0 / bpm
    best_offset, best_energy = 0, -1.0
    for offset in range(beats_per_measure):
        times = np.arange(phase + offset * beat, len(env) / frames_per_sec,
                          beat * beats_per_measure)
        idx = np.clip((times * frames_per_sec).astype(int), 0, len(env) - 1)
        energy = float(env[idx].sum()) if len(idx) else 0.0
        if energy > best_energy:
            best_offset, best_energy = offset, energy
    return phase + best_offset * beat


def chroma_histogram(x: np.ndarray, sr: int, hop: int = 1024, frame_len: int = 4096) -> np.ndarray:
    window = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)
    valid = (freqs >= 50) & (freqs <= 4000)
    pitch_classes = np.round(69 + 12 * np.log2(np.maximum(freqs[valid], 1) / 440.0)).astype(int) % 12
    chroma = np.zeros(12)
    for start in range(0, max(1, len(x) - frame_len), hop):
        mag = np.abs(np.fft.rfft(x[start:start + frame_len] * window))[valid]
        np.add.at(chroma, pitch_classes, mag)
    return chroma


def bass_chroma_histogram(x: np.ndarray, sr: int) -> np.ndarray:
    """Pitch-class histogram of the low band (40-250 Hz): bass roots anchor the tonic."""
    frame_len, hop = 8192, 2048
    window = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sr)
    valid = (freqs >= 40) & (freqs <= 250)
    pitch_classes = np.round(69 + 12 * np.log2(np.maximum(freqs[valid], 1) / 440.0)).astype(int) % 12
    chroma = np.zeros(12)
    for start in range(0, max(1, len(x) - frame_len), hop):
        mag = np.abs(np.fft.rfft(x[start:start + frame_len] * window))[valid]
        np.add.at(chroma, pitch_classes, mag)
    return chroma


def phrase_final_hist(notes: list[dict]) -> np.ndarray:
    """Pitch classes of phrase-final notes (gap > 0.5 s after, plus the last note).

    Phrases usually resolve onto the tonic/dominant; this counters the
    Krumhansl profile's tendency to pick the dominant key on pentatonic
    melodies (benchmark: Teresa Teng, true Db detected as G#).
    """
    hist = np.zeros(12)
    for i, note in enumerate(notes):
        gap = (notes[i + 1]["start"] - note["end"]) if i + 1 < len(notes) else 9.0
        if gap > 0.5:
            hist[note["midi"] % 12] += 1.0 + (note["end"] - note["start"])
    if notes:
        hist[notes[-1]["midi"] % 12] += 3.0
    return hist


def estimate_key(chroma: np.ndarray, melody_hist: np.ndarray,
                 bass_chroma: np.ndarray | None = None,
                 final_hist: np.ndarray | None = None) -> list[dict]:
    combined = chroma / (chroma.sum() + 1e-12) + 1.5 * melody_hist / (melody_hist.sum() + 1e-12)
    if bass_chroma is not None and bass_chroma.sum() > 0:
        combined = combined + bass_chroma / bass_chroma.sum()
    final_norm = None
    if final_hist is not None and final_hist.sum() > 0:
        final_norm = final_hist / final_hist.sum()
        combined = combined + final_norm
    candidates = []
    for root in range(12):
        for mode, profile in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            rotated = np.roll(profile, root)
            score = float(np.corrcoef(combined, rotated)[0, 1])
            if final_norm is not None:
                score += (0.8 if mode == "major" else 0.3) * float(final_norm[root])
            candidates.append({"root": root, "mode": mode, "score": round(score, 3),
                               "name": NOTE_NAMES[root] + ("m" if mode == "minor" else "")})
    return sorted(candidates, key=lambda c: -c["score"])


def parse_key(text: str) -> tuple[int, str]:
    text = text.strip()
    minor = text.endswith("m") and not text.endswith("maj")
    name = text[:-1] if minor else text
    name = name.replace("♯", "#").replace("♭", "b")
    flats = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
    name = flats.get(name, name)
    if name not in NOTE_NAMES:
        raise ValueError(f"Unknown key: {text} (examples: C, G, F#, Bb, Am)")
    return NOTE_NAMES.index(name), ("minor" if minor else "major")


# ------------------------------------------------------------------ rendering
def quantize_notes(notes: list[dict], bpm: float, first_beat: float,
                   subdivision: int) -> list[dict]:
    beat = 60.0 / bpm
    grid = beat / subdivision
    quantized = []
    for note in notes:
        start_units = int(round((note["start"] - first_beat) / grid))
        end_units = int(round((note["end"] - first_beat) / grid))
        if end_units <= start_units:
            end_units = start_units + 1
        quantized.append({**note, "start_units": start_units, "end_units": end_units})
    quantized.sort(key=lambda n: n["start_units"])
    # resolve overlaps: earlier note yields to the next onset
    for i in range(len(quantized) - 1):
        if quantized[i]["end_units"] > quantized[i + 1]["start_units"]:
            quantized[i]["end_units"] = quantized[i + 1]["start_units"]
    quantized = [n for n in quantized if n["end_units"] > n["start_units"]]
    # merge adjacent same-pitch notes with no gap
    merged: list[dict] = []
    for note in quantized:
        if (merged and merged[-1]["midi"] == note["midi"]
                and merged[-1]["end_units"] == note["start_units"]
                and not merged[-1].get("triplet") and not note.get("triplet")):
            merged[-1]["end_units"] = note["end_units"]
        else:
            merged.append(note)
    return merged


def clean_quantized(quantized: list[dict], whisper_words: list[dict] | None,
                    bpm: float, first_beat: float, shift: int,
                    subdivision: int, jump: int = 7) -> tuple[list[dict], dict]:
    """Drop likely transcription fragments from quantized notes.

    Two conservative rules, both reported in the returned stats:
    - intro junk: notes that end well before the first Whisper word
      (separation bleed / accompaniment pickup, not singing);
    - isolated one-grid-unit notes jumping far from both neighbours
      with no Whisper syllable onset nearby (pitch-tracking glitches).
    Real ornaments that carry a syllable are kept.
    """
    grid = 60.0 / bpm / subdivision
    def start_sec(n): return first_beat + (n["start_units"] + shift) * grid
    def end_sec(n): return first_beat + (n["end_units"] + shift) * grid
    stats = {"intro_dropped": 0, "fragment_dropped": 0}
    notes = list(quantized)
    if whisper_words:
        first_word = min(w["start"] for w in whisper_words)
        kept = [n for n in notes if end_sec(n) > first_word - 0.35]
        stats["intro_dropped"] = len(notes) - len(kept)
        notes = kept
    onsets = []
    if whisper_words:
        for w in whisper_words:
            chars = max(1, len(w["word"].strip()))
            step = (w["end"] - w["start"]) / chars
            onsets.extend(w["start"] + step * k for k in range(chars))
    def has_onset(n):
        return any(start_sec(n) - 0.25 <= t < end_sec(n) + 0.15 for t in onsets)
    cleaned = []
    for i, n in enumerate(notes):
        if n["end_units"] - n["start_units"] <= 1 and not has_onset(n):
            prev_n = notes[i - 1] if i > 0 else None
            next_n = notes[i + 1] if i + 1 < len(notes) else None
            # Loose rule: a fragment must BOTH jump far in pitch from
            # both neighbours AND sit isolated by a rest gap on at
            # least one side. Near-pitch ornaments after a breath are
            # kept; only true pitch glitches are dropped.
            jump_prev = prev_n is None or abs(n["midi"] - prev_n["midi"]) > jump
            jump_next = next_n is None or abs(n["midi"] - next_n["midi"]) > jump
            gap_prev = prev_n is None or prev_n["end_units"] < n["start_units"]
            gap_next = next_n is None or next_n["start_units"] > n["end_units"]
            if jump_prev and jump_next and (gap_prev or gap_next):
                stats["fragment_dropped"] += 1
                continue
        cleaned.append(n)
    # Ornament absorption (benchmark 2026-12-28): most extra notes are
    # one-grid-unit pitch wobbles next to a longer note, carrying no
    # syllable. Absorb them into the adjacent longer neighbour when the
    # pitch is within 2 semitones (or sandwiched between same-pitch
    # notes); syllable-carrying notes are never absorbed.
    def has_onset_wide(n):
        return any(start_sec(n) - 0.25 <= t < end_sec(n) + 0.15 for t in onsets)
    merged_notes: list[dict] = []
    stats["ornament_merged"] = 0
    for i, n in enumerate(cleaned):
        short = n["end_units"] - n["start_units"] <= 1
        if short and not has_onset_wide(n) and merged_notes:
            prev_n = merged_notes[-1]
            next_n = cleaned[i + 1] if i + 1 < len(cleaned) else None
            adjacent_prev = prev_n["end_units"] == n["start_units"]
            near_prev = abs(n["midi"] - prev_n["midi"]) <= 2
            sandwich = (next_n is not None and adjacent_prev
                        and next_n["start_units"] == n["end_units"]
                        and next_n["midi"] == prev_n["midi"])
            if adjacent_prev and (near_prev or sandwich):
                prev_n["end_units"] = n["end_units"]
                stats["ornament_merged"] += 1
                continue
        merged_notes.append(n)
    # Second pass: short wobble right before a longer near-pitch note
    # (e.g. approach note) is absorbed forward.
    final_notes: list[dict] = []
    for i, n in enumerate(merged_notes):
        short = n["end_units"] - n["start_units"] <= 1
        next_n = merged_notes[i + 1] if i + 1 < len(merged_notes) else None
        if (short and not has_onset_wide(n) and next_n is not None
                and next_n["start_units"] == n["end_units"]
                and next_n["end_units"] - next_n["start_units"] >= 2
                and abs(n["midi"] - next_n["midi"]) <= 2):
            next_n["start_units"] = n["start_units"]
            stats["ornament_merged"] += 1
            continue
        final_notes.append(n)
    # Passing-tone absorption: a one-grid note sitting between two
    # adjacent neighbours with pitch between theirs is a slide/approach
    # artefact, not a melody note (benchmark: extra -11, exact -2).
    passing_notes: list[dict] = []
    for i, n in enumerate(final_notes):
        prev_n = passing_notes[-1] if passing_notes else None
        next_n = final_notes[i + 1] if i + 1 < len(final_notes) else None
        if (n["end_units"] - n["start_units"] <= 1 and prev_n is not None
                and next_n is not None
                and prev_n["end_units"] == n["start_units"]
                and next_n["start_units"] == n["end_units"]
                and min(prev_n["midi"], next_n["midi"]) <= n["midi"]
                <= max(prev_n["midi"], next_n["midi"])
                and 0 < abs(prev_n["midi"] - next_n["midi"]) <= 3):
            prev_n["end_units"] = n["end_units"]
            stats["ornament_merged"] += 1
            continue
        passing_notes.append(n)
    return passing_notes, stats


def duration_token(symbol: str, beats: float) -> str:
    """Render one note/rest of the given length in beats as 簡譜 text."""
    whole = int(beats)
    frac = beats - whole
    if beats >= 1:
        if frac < 1e-6:
            return " ".join([symbol] + ["-"] * (whole - 1))
        if abs(frac - 0.5) < 1e-6:
            if whole == 1:
                return symbol + "."
            # e.g. 2.5 beats: half note tied to an eighth (no tie for rests)
            tie = "~" if symbol != "0" else ""
            return " ".join([symbol] + ["-"] * (whole - 1)) + tie + f" {symbol}_"
        # other fractions (sixteenth grid): dotted note tied to remainder
        tie = "~" if symbol != "0" else ""
        remainder = duration_token(symbol, frac)
        return " ".join([symbol] + ["-"] * max(0, whole - 1)) + tie + f" {remainder}"
    if abs(beats - 0.75) < 1e-6:
        return symbol + "._"
    if abs(beats - 0.5) < 1e-6:
        return symbol + "_"
    if abs(beats - 0.25) < 1e-6:
        return symbol + "__"
    return symbol + "_"


def note_symbol(midi: int, tonic_root: int, tonic_ref: int) -> str:
    degree, accidental = DEGREE_MAP[(midi - tonic_root) % 12]
    octave = math.floor((midi - tonic_ref) / 12)
    marks = "'" * octave if octave > 0 else "," * (-octave)
    return f"{accidental}{degree}{marks}"


def render_jianpu(quantized: list[dict], subdivision: int, beats_per_measure: int,
                  tonic_root: int) -> list[str]:
    if not quantized:
        return []
    median_midi = float(np.median([n["midi"] for n in quantized]))
    tonic_ref = min(
        (tonic_root + 12 * k for k in range(3, 8)),
        key=lambda ref: abs(median_midi - (ref + 5)),
    )
    units_per_measure = beats_per_measure * subdivision
    first_unit = min(n["start_units"] for n in quantized)
    # start on a measure boundary at or before the first note
    start_measure_unit = (first_unit // units_per_measure) * units_per_measure
    last_unit = max(n["end_units"] for n in quantized)
    # build a unit timeline of (symbol or None for rest, tie_from_previous)
    timeline: dict[int, tuple[str, int]] = {}
    for note in quantized:
        symbol = note_symbol(note["midi"], tonic_root, tonic_ref)
        timeline[note["start_units"]] = (symbol, note["end_units"] - note["start_units"],
                                          bool(note.get("triplet")))
    measures: list[str] = []
    unit = start_measure_unit
    while unit < last_unit:
        tokens: list[str] = []
        measure_end = unit + units_per_measure
        cursor = unit
        while cursor < measure_end:
            entry = timeline.get(cursor)
            if entry is None:
                # rest until next note or measure end
                next_start = min([u for u in timeline if u > cursor] + [measure_end])
                rest_end = min(next_start, measure_end)
                tokens.append(duration_token("0", (rest_end - cursor) / subdivision))
                cursor = rest_end
            else:
                symbol, length, is_triplet = entry
                piece = min(length, measure_end - cursor)
                token = duration_token(symbol, piece / subdivision)
                if is_triplet:
                    token = token.split(" ")[0] + "^3" + (" " + " ".join(token.split(" ")[1:]) if " " in token else "")
                if piece < length:
                    token += "~"  # tied into next measure
                tokens.append(token)
                if piece < length:
                    timeline[measure_end] = (symbol, length - piece, False)
                cursor += piece
        measures.append(" ".join(tokens))
        unit = measure_end
    return measures


def detect_triplets(notes: list[dict], bpm: float, first_beat: float) -> int:
    """Flag eighth-note triplets: three onsets evenly filling one beat.

    Conservative: onsets must land near 0, 1/3, 2/3 of the same beat
    (within 0.09 beat) with no fourth onset in that beat. Flagged notes
    keep their grid position; the renderer draws the triplet bracket.
    """
    beat = 60.0 / bpm
    by_beat: dict[int, list[dict]] = {}
    for n in notes:
        pos = (n["start"] - first_beat) / beat
        by_beat.setdefault(int(math.floor(pos + 0.09)), []).append((pos, n))
    groups = 0
    for beat_idx, items in by_beat.items():
        if len(items) != 3:
            continue
        fracs = sorted(p - beat_idx for p, _ in items)
        if all(abs(f - t) <= 0.09 for f, t in zip(fracs, (0.0, 1/3, 2/3))):
            for _, n in items:
                n["triplet"] = True
            groups += 1
    return groups


def detect_repeats(measures: list[str]) -> dict[int, str]:
    """Find later exact repeats of a >=2-measure block.

    Returns {measure_index: label} for the first measure of each repeat,
    e.g. "↻ 與第 5 小節起相同". Annotation only: the score itself is
    not rewritten with repeat barlines, so nothing is silently dropped.
    """
    norm = [" ".join(m.split()) for m in measures]
    labels: dict[int, str] = {}
    covered: set[int] = set()
    n = len(norm)
    for length in range(min(8, n // 2), 1, -1):
        seen: dict[tuple, int] = {}
        for i in range(n - length + 1):
            key = tuple(norm[i:i + length])
            if all(not k or set(k.split()) <= {"0", "-", "0_", "0__"} for k in key):
                continue
            if key in seen and i >= seen[key] + length and i not in covered:
                labels[i] = f"↻ 與第 {seen[key] + 1} 小節起相同（{length} 小節）"
                covered.update(range(i, i + length))
            elif key not in seen:
                seen[key] = i
    return labels


def write_pdf_from_png(png_path: Path, pdf_path: Path, ffmpeg: str) -> bool:
    """Printable A4 PDF: slice the score PNG into pages and embed as JPEG.

    Pure-stdlib PDF writer (no extra dependencies); ffmpeg does the
    cropping/encoding. Returns False when conversion fails.
    """
    import struct as _struct
    import tempfile
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return False
    img_w, img_h = _struct.unpack(">II", data[16:24])
    page_w, page_h, margin = 595.0, 842.0, 36.0
    draw_w = page_w - 2 * margin
    scale = draw_w / img_w
    slice_h = int((page_h - 2 * margin) / scale)
    pages = []
    with tempfile.TemporaryDirectory() as tmp:
        y = 0
        while y < img_h:
            h = min(slice_h, img_h - y)
            jpg = Path(tmp) / f"page{len(pages)}.jpg"
            r = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                 "-i", str(png_path), "-vf", f"crop={img_w}:{h}:0:{y}",
                 "-q:v", "3", str(jpg)], capture_output=True)
            if r.returncode != 0 or not jpg.exists():
                return False
            pages.append((jpg.read_bytes(), h))
            y += h
    objects: list[bytes] = []
    def add(obj: bytes) -> int:
        objects.append(obj)
        return len(objects)
    page_ids = []
    content_ids = []
    image_ids = []
    for jpg_bytes, h in pages:
        draw_h = h * scale
        img_id = add(b"<< /Type /XObject /Subtype /Image /Width " + str(img_w).encode()
                     + b" /Height " + str(h).encode()
                     + b" /ColorSpace /DeviceRGB /BitsPerComponent 8"
                     + b" /Filter /DCTDecode /Length " + str(len(jpg_bytes)).encode()
                     + b" >>\nstream\n" + jpg_bytes + b"\nendstream")
        content = (f"q {draw_w:.1f} 0 0 {draw_h:.1f} {margin} "
                   f"{page_h - margin - draw_h:.1f} cm /Im{img_id} Do Q").encode()
        content_id = add(b"<< /Length " + str(len(content)).encode()
                         + b" >>\nstream\n" + content + b"\nendstream")
        image_ids.append(img_id); content_ids.append(content_id)
    pages_id_placeholder = len(objects) + len(pages) + 1
    for img_id, content_id in zip(image_ids, content_ids):
        page_ids.append(add(
            f"<< /Type /Page /Parent {pages_id_placeholder} 0 R "
            f"/MediaBox [0 0 {page_w:.0f} {page_h:.0f}] "
            f"/Resources << /XObject << /Im{img_id} {img_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode()))
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    pages_id = add(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode())
    catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode())
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref}\n%%EOF\n").encode()
    pdf_path.write_bytes(bytes(out))
    return True


def write_midi(path: Path, quantized: list[dict], subdivision: int, bpm: float) -> None:
    ticks_per_beat = 480
    events: list[tuple[int, bytes]] = []
    tempo_us = int(60_000_000 / bpm)
    events.append((0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big")))
    for note in quantized:
        start_tick = int(note["start_units"] * ticks_per_beat / subdivision)
        end_tick = int(note["end_units"] * ticks_per_beat / subdivision)
        events.append((start_tick, bytes([0x90, note["midi"], 88])))
        events.append((end_tick, bytes([0x80, note["midi"], 0])))
    events.sort(key=lambda e: (e[0], e[1][0] != 0x80))

    def vlq(value: int) -> bytes:
        out = [value & 0x7F]
        value >>= 7
        while value:
            out.append(0x80 | (value & 0x7F))
            value >>= 7
        return bytes(reversed(out))

    track = b""
    last_tick = 0
    for tick, data in events:
        track += vlq(max(0, tick - last_tick)) + data
        last_tick = tick
    track += vlq(0) + b"\xff\x2f\x00"
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat)
    path.write_bytes(header + b"MTrk" + struct.pack(">I", len(track)) + track)




def _parse_score_token(tok: str) -> dict:
    """Parse one text-notation token for the SVG renderer."""
    tie = tok.endswith("~")
    tok = tok.rstrip("~")
    triplet = tok.endswith("^3")
    tok = tok.removesuffix("^3")
    if tok == "-":
        return {"kind": "dash", "tie": tie, "dur": 1.0, "beams": 0, "triplet": False}
    # duration_token writes dotted eighths as "5._" (dot before underline)
    # and dotted quarters as "5."; accept the dot on either side.
    m = re.match(r"^(#|b)?([0-7])([',]*)(\.?)(_{0,2})(\.?)$", tok)
    if not m:
        return {"kind": "raw", "text": tok, "tie": tie, "dur": 1.0, "beams": 0, "triplet": triplet}
    acc, deg, octv, dot_before, under, dot_after = m.groups()
    dot = dot_before or dot_after
    dur = {0: 1.0, 1: 0.5, 2: 0.25}[len(under)] * (1.5 if dot else 1)
    return {"kind": "note", "acc": acc or "", "deg": deg,
            "octave": octv.count("'") - octv.count(","),
            "beams": len(under), "dotted": bool(dot), "tie": tie, "dur": dur,
            "triplet": triplet}


def render_jianpu_svg(measures: list[str], title: str, tonic_name: str,
                      beats_per_measure: int, bpm: float,
                      subtitle: str = "AI 扒譜草稿",
                      lyrics: dict | None = None,
                      repeats: dict | None = None) -> str:
    """Render standard numbered notation as SVG.

    Eighth notes carry one underline, sixteenths two, grouped by beat;
    octave dots go above/below the digit; dashes extend long notes;
    ties are drawn as arcs. This is the layout readers of 簡譜 expect,
    unlike the plain-text token form kept for editing.
    """
    width, margin, top = 1240, 50, 170
    line_h = 152 if lyrics else 118
    # Pack measures into lines by density: dense sixteenth-note measures
    # get more room instead of crowding glyphs into a fixed 4-per-line grid.
    avail = width - 2 * margin
    def measure_need(m: str) -> float:
        toks = m.split()
        return max(210.0, 34.0 * len(toks) + 34.0)
    packed: list[list[int]] = []
    cur: list[int] = []
    cur_w = 0.0
    for idx_m, m in enumerate(measures):
        need = measure_need(m)
        if cur and cur_w + need > avail:
            packed.append(cur); cur, cur_w = [], 0.0
        cur.append(idx_m); cur_w += need
    if cur:
        packed.append(cur)
    lines = max(1, len(packed))
    height = top + lines * line_h + 40
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"Noto Serif TC","Songti TC",serif;fill:#111}'
        '.num{font-size:30px}.small{font-size:17px}'
        '.title{font-size:40px;font-weight:700}.sub{font-size:19px}'
        '.lyric{font-size:21px}</style>',
        f'<text class="title" x="{width // 2}" y="62" text-anchor="middle">'
        f'{html.escape(title)}</text>',
        f'<text class="sub" x="{width // 2}" y="94" text-anchor="middle">'
        f'（{html.escape(subtitle)}）</text>',
        f'<text class="sub" x="{margin}" y="128">♩ = {bpm:.0f}</text>',
        f'<text class="sub" x="{margin}" y="154">1 = {html.escape(tonic_name)}'
        f'　{beats_per_measure}/4</text>',
    ]
    for li, line_measures in enumerate(packed):
        line_notes = []  # (x, kind, dur, triplet) for slurs/brackets
        y = top + li * line_h + 44
        needs = [measure_need(measures[i]) for i in line_measures]
        scale = avail / max(sum(needs), 1.0)
        x_cursor = float(margin)
        for idx, need in zip(line_measures, needs):
            slot_w = need * scale
            x0 = x_cursor
            x_cursor += slot_w
            toks = [_parse_score_token(t) for t in measures[idx].split()]
            weights = [1.0 if t["kind"] != "note" or t["beams"] == 0 else 0.62
                       for t in toks]
            unit = (slot_w - 26) / max(sum(weights), beats_per_measure)
            xs, pos, cx, p = [], [], x0 + 14, 0.0
            for t, w in zip(toks, weights):
                xs.append(cx + unit * w / 2)
                cx += unit * w
                pos.append(p)
                p += t["dur"]
            i = 0
            while i < len(toks):
                if toks[i]["kind"] == "note" and toks[i]["beams"] >= 1:
                    beat = int(pos[i] // 1)
                    j = i
                    while (j + 1 < len(toks) and toks[j + 1]["kind"] == "note"
                           and toks[j + 1]["beams"] >= 1
                           and int(pos[j + 1] // 1) == beat):
                        j += 1
                    out.append(f'<line x1="{xs[i] - 11:.1f}" y1="{y + 12}" '
                               f'x2="{xs[j] + 11:.1f}" y2="{y + 12}" '
                               f'stroke="#111" stroke-width="2.4"/>')
                    k = i
                    while k <= j:
                        if toks[k]["beams"] >= 2:
                            end = k
                            while end + 1 <= j and toks[end + 1]["beams"] >= 2:
                                end += 1
                            out.append(f'<line x1="{xs[k] - 11:.1f}" y1="{y + 19}" '
                                       f'x2="{xs[end] + 11:.1f}" y2="{y + 19}" '
                                       f'stroke="#111" stroke-width="2.2"/>')
                            k = end + 1
                        else:
                            k += 1
                    i = j + 1
                else:
                    i += 1
            for ti, (t, x) in enumerate(zip(toks, xs)):
                if lyrics and (idx, ti) in lyrics:
                    out.append(f'<text class="lyric" x="{x:.1f}" y="{y + 62}" '
                               f'text-anchor="middle">{html.escape(lyrics[(idx, ti)])}</text>')
                if t["kind"] == "dash":
                    out.append(f'<text class="num" x="{x:.1f}" y="{y}" '
                               f'text-anchor="middle">–</text>')
                    continue
                if t["kind"] == "raw":
                    out.append(f'<text class="num" x="{x:.1f}" y="{y}" '
                               f'text-anchor="middle">{html.escape(t["text"])}</text>')
                    continue
                if t["acc"]:
                    out.append(f'<text class="small" x="{x - 17:.1f}" y="{y - 12}" '
                               f'text-anchor="middle">{t["acc"]}</text>')
                out.append(f'<text class="num" x="{x:.1f}" y="{y}" '
                           f'text-anchor="middle">{t["deg"]}</text>')
                for d in range(abs(t["octave"])):
                    dy = (y - 38 - d * 11 if t["octave"] > 0
                          else y + (30 if t["beams"] else 16) + d * 11)
                    out.append(f'<circle cx="{x:.1f}" cy="{dy}" r="3.2" fill="#111"/>')
                if t["dotted"]:
                    out.append(f'<circle cx="{x + 17:.1f}" cy="{y - 8}" r="3" fill="#111"/>')
                if t["tie"]:
                    out.append(f'<path d="M {x - 2:.1f} {y - 40} '
                               f'Q {x + 22:.1f} {y - 54} {x + 46:.1f} {y - 40}" '
                               f'fill="none" stroke="#111" stroke-width="1.8"/>')
            if repeats and idx in repeats:
                out.append(f'<text class="small" x="{x0 + 4:.1f}" y="{y - 78}" '
                           f'fill="#555">{html.escape(repeats[idx])}</text>')
            for t, x in zip(toks, xs):
                line_notes.append((x, t))
            bx = x0 + slot_w - 6
            out.append(f'<line x1="{bx:.1f}" y1="{y - 34}" x2="{bx:.1f}" '
                       f'y2="{y + 22}" stroke="#111" stroke-width="1.6"/>')
        # phrase slurs: arcs over note runs separated by rests >= 1 beat
        run = []
        def flush(run):
            notes_run = [(x, t) for x, t in run
                         if t["kind"] == "note" and t["deg"] != "0"]
            for start in range(0, len(notes_run), 10):
                chunk = notes_run[start:start + 10]
                if len(chunk) >= 3:
                    x1, x2 = chunk[0][0], chunk[-1][0]
                    if x2 - x1 > 40:
                        lift = min(26.0, 12.0 + (x2 - x1) / 28.0)
                        out.append(f'<path d="M {x1:.1f} {y - 44} '
                                   f'Q {(x1 + x2) / 2:.1f} {y - 44 - lift:.1f} {x2:.1f} {y - 44}" '
                                   f'fill="none" stroke="#111" stroke-width="1.6"/>')
        rest_gap = 0.0
        for x, t in line_notes:
            if t["kind"] == "note" and t["deg"] == "0":
                rest_gap += t["dur"]
                if rest_gap >= 1.0:
                    flush(run); run = []; rest_gap = 0.0
                continue
            if t["kind"] == "note":
                rest_gap = 0.0
            run.append((x, t))
        flush(run)
        # triplet brackets: consecutive triplet-flagged notes in groups of 3
        trip = [(x, t) for x, t in line_notes if t.get("triplet")]
        for g in range(0, len(trip) - 2, 3):
            grp = trip[g:g + 3]
            x1, x2 = grp[0][0] - 12, grp[-1][0] + 12
            out.append(f'<path d="M {x1:.1f} {y - 40} L {x1:.1f} {y - 48} '
                       f'L {x2:.1f} {y - 48} L {x2:.1f} {y - 40}" fill="none" '
                       f'stroke="#111" stroke-width="1.4"/>')
            out.append(f'<text class="small" x="{(x1 + x2) / 2:.1f}" y="{y - 52}" '
                       f'text-anchor="middle">3</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"




def align_lyrics(measures: list[str], lyrics_text: str) -> tuple[dict, dict]:
    """Align lyric characters to score notes, one character per note.

    Returns ({(measure_index, token_index): character}, stats). Rests,
    extension dashes and tie continuations never receive a character.
    When there are fewer characters than notes (melisma, ornaments, or
    transcription fragments), a dynamic-programming alignment prefers
    longer notes, notes on the beat, and line starts after a rest gap;
    skipped notes are melisma. Extra characters are reported, not forced.
    """
    events = []  # (measure_idx, token_idx, duration, beat_pos, gap_before)
    gap = 0.0
    prev_tie = False
    for mi, measure in enumerate(measures):
        pos = 0.0
        for ti, tok in enumerate(measure.split()):
            parsed = _parse_score_token(tok)
            if parsed["kind"] == "note" and parsed["deg"] != "0" and not prev_tie:
                events.append((mi, ti, parsed["dur"], pos, gap))
                gap = 0.0
            else:
                gap += parsed["dur"]
            prev_tie = parsed["tie"]
            pos += parsed["dur"]

    chars = []  # (character, starts_new_line)
    for line in lyrics_text.splitlines():
        line_chars = [c for c in line.strip()
                      if not c.isspace() and c not in "，。！？、；：「」『』（）()…—·,.!?;:'\""]
        for k, c in enumerate(line_chars):
            chars.append((c, k == 0 and bool(chars)))

    n, m = len(chars), len(events)
    neg = float("-inf")
    dp = [[neg] * (m + 1) for _ in range(n + 1)]
    choice = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == neg:
                continue
            if j < m:  # skip note: melisma / fragment
                if dp[i][j] - 0.25 > dp[i][j + 1]:
                    dp[i][j + 1] = dp[i][j] - 0.25
                    choice[i][j + 1] = ("skip-note", i, j)
            if i < n and j < m:  # assign character to note
                _, _, dur, pos, gap_before = events[j]
                reward = 1.0 + min(dur, 2.0) * 0.6
                if abs(pos - round(pos)) < 1e-6:
                    reward += 0.5
                if chars[i][1]:  # new lyric line prefers a preceding gap
                    reward += 0.8 if gap_before >= 1.0 else -0.8
                if dp[i][j] + reward > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = dp[i][j] + reward
                    choice[i + 1][j + 1] = ("assign", i, j)
            if i < n:  # skip character (only when notes run out)
                if dp[i][j] - 3.0 > dp[i + 1][j]:
                    dp[i + 1][j] = dp[i][j] - 3.0
                    choice[i + 1][j] = ("skip-char", i, j)

    aligned = {}
    i, j = n, m
    while (i, j) != (0, 0):
        step = choice[i][j]
        if step is None:
            break
        kind, pi, pj = step
        if kind == "assign":
            mi, ti = events[pj][0], events[pj][1]
            aligned[(mi, ti)] = chars[pi][0]
        i, j = pi, pj
    stats = {"lyric_chars": n, "score_notes": m,
             "aligned_chars": len(aligned),
             "unaligned_chars": n - len(aligned),
             "notes_without_lyric": m - len(aligned)}
    return aligned, stats




def _lyric_units(lyrics_text: str) -> list[tuple[str, bool]]:
    """Split lyric text into alignable units (CJK chars / latin words)."""
    units = []
    for line in lyrics_text.splitlines():
        tokens = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[^\s，。！？、；：「」『』（）()…—·,.!?;:'\"0-9]",
                            line.strip())
        for k, tok in enumerate(tokens):
            units.append((tok, k == 0 and bool(units)))
    return units


def align_lyrics_timed(measures: list[str], lyrics_text: str,
                       whisper_words: list[dict],
                       note_times: list[tuple[int, int, float]]) -> tuple[dict, dict]:
    """Place lyric units using Whisper timing as the position reference.

    Web/user lyric text supplies the correct characters; Whisper word
    timestamps say when each character was sung. A monotonic alignment
    matches lyric units to Whisper words (exact character match rewarded,
    mismatches allowed for homophones), each unit inherits a sung time,
    and the unit is placed on the score note whose onset is nearest
    at-or-before that time. Units Whisper never heard (different version,
    skipped section) are reported instead of being forced into place.

    note_times: [(measure_idx, token_idx, onset_seconds)] for lyric-eligible
    notes, in score order.
    """
    units = _lyric_units(lyrics_text)
    heard = []
    for w in whisper_words:
        for ch in w["word"].strip():
            if ch.isspace() or ch in "，。！？、；：,.!?;:'\"":
                continue
            heard.append((ch, w["start"]))
    n, m = len(units), len(heard)
    neg = float("-inf")
    dp = [[neg] * (m + 1) for _ in range(n + 1)]
    choice = [[None] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if dp[i][j] == neg:
                continue
            if j < m and dp[i][j] - 0.4 > dp[i][j + 1]:  # heard extra word
                dp[i][j + 1] = dp[i][j] - 0.4
                choice[i][j + 1] = ("skip-heard", i, j)
            if i < n and j < m:
                unit = units[i][0]
                match = 2.0 if unit == heard[j][0] else (
                    0.6 if unit.lower() == heard[j][0].lower() else -0.2)
                if dp[i][j] + match > dp[i + 1][j + 1]:
                    dp[i + 1][j + 1] = dp[i][j] + match
                    choice[i + 1][j + 1] = ("match", i, j)
            if i < n and dp[i][j] - 1.2 > dp[i + 1][j]:  # unit not heard
                dp[i + 1][j] = dp[i][j] - 1.2
                choice[i + 1][j] = ("skip-unit", i, j)

    unit_times: dict[int, float] = {}
    exact = 0
    i, j = n, m
    while (i, j) != (0, 0):
        step = choice[i][j]
        if step is None:
            break
        kind, pi, pj = step
        if kind == "match":
            unit_times[pi] = heard[pj][1]
            if units[pi][0] == heard[pj][0]:
                exact += 1
        i, j = pi, pj

    # Place timed units on notes with a monotonic one-to-one alignment:
    # cost grows with |note onset - sung time|, skipping a note (melisma)
    # or a unit (version difference) costs a fixed penalty. This avoids
    # several characters collapsing onto the same note.
    timed = sorted(unit_times.items())  # [(unit_index, sung_time)]
    nn, mm = len(timed), len(note_times)
    dp2 = [[neg] * (mm + 1) for _ in range(nn + 1)]
    choice2 = [[None] * (mm + 1) for _ in range(nn + 1)]
    dp2[0][0] = 0.0
    for i in range(nn + 1):
        for j in range(mm + 1):
            if dp2[i][j] == neg:
                continue
            if j < mm and dp2[i][j] - 0.35 > dp2[i][j + 1]:
                dp2[i][j + 1] = dp2[i][j] - 0.35
                choice2[i][j + 1] = ("skip-note", i, j)
            if i < nn and dp2[i][j] - 2.0 > dp2[i + 1][j]:
                dp2[i + 1][j] = dp2[i][j] - 2.0
                choice2[i + 1][j] = ("skip-unit", i, j)
            if i < nn and j < mm:
                dist = abs(note_times[j][2] - timed[i][1])
                reward = 2.5 - min(dist, 3.0) * 1.0
                if dp2[i][j] + reward > dp2[i + 1][j + 1]:
                    dp2[i + 1][j + 1] = dp2[i][j] + reward
                    choice2[i + 1][j + 1] = ("place", i, j)
    aligned: dict[tuple[int, int], str] = {}
    i, j = nn, mm
    while (i, j) != (0, 0):
        step = choice2[i][j]
        if step is None:
            break
        kind, pi, pj = step
        if kind == "place":
            mi, ti = note_times[pj][0], note_times[pj][1]
            aligned[(mi, ti)] = units[timed[pi][0]][0]
        i, j = pi, pj
    stats = {"lyric_units": n, "whisper_chars": m, "exact_matches": exact,
             "timed_units": len(unit_times), "placed_units": len(aligned),
             "unplaced_units": n - len(aligned),
             "score_notes": len(note_times),
             "notes_without_lyric": len(note_times) - len(aligned),
             "method": "web-lyrics-text + whisper-timing"}
    return aligned, stats




def fetch_lyrics_text(url: str) -> str:
    """Fetch a lyrics page and extract the lyric lines (text only).

    Heuristic extraction: collect visible text lines, drop navigation /
    credit lines, and keep the longest run of lyric-like lines. Timing
    from the page is never used; placement comes from Whisper timing.
    """
    import urllib.request
    from html.parser import HTMLParser

    class TextLines(HTMLParser):
        def __init__(self):
            super().__init__()
            self.lines: list[str] = []
            self._buf: list[str] = []
            self._skip = 0

        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style", "noscript"):
                self._skip += 1
            if tag in ("br", "p", "div", "li", "tr"):
                self._flush()

        def handle_endtag(self, tag):
            if tag in ("script", "style", "noscript") and self._skip:
                self._skip -= 1
            if tag in ("p", "div", "li", "tr"):
                self._flush()

        def _flush(self):
            text = "".join(self._buf).strip()
            if text:
                self.lines.append(text)
            self._buf = []

        def handle_data(self, data):
            if not self._skip:
                self._buf.append(data)

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        page = resp.read().decode(charset, errors="replace")
    parser = TextLines()
    parser.feed(page)
    parser._flush()

    credit = re.compile(r"^(作詞|作曲|編曲|製作|演唱|歌手|專輯|詞|曲)[:：]")
    junk = re.compile(r"(版權|copyright|隱私|登入|註冊|分享|廣告|歌詞網|首頁)", re.I)
    lines = [ln for ln in parser.lines
             if 2 <= len(ln) <= 60 and not credit.match(ln) and not junk.search(ln)]
    # Longest run of lines that look like lyrics (mostly CJK or words).
    best: list[str] = []
    run: list[str] = []
    for ln in lines:
        letters = sum(c.isalpha() for c in ln)
        if letters >= max(2, len(ln) * 0.6):
            run.append(ln)
            if len(run) > len(best):
                best = list(run)
        else:
            run = []
    if len(best) < 4:
        raise SystemExit(f"Could not extract lyrics from {url}; "
                         "save the lyrics to a file and use --lyrics instead")
    return "\n".join(best)




def split_notes_by_syllables(quantized: list[dict], whisper_words: list[dict],
                             bpm: float, first_beat: float, shift: int,
                             subdivision: int) -> tuple[list[dict], int]:
    """Split merged same-pitch notes back into one note per sung syllable.

    Pitch tracking merges consecutive syllables sung on the same pitch
    into one long note, leaving lyric characters nowhere to sit. Whisper
    word onsets inside such a note mark where each syllable started, so
    the note is cut at those onsets (snapped to the quantization grid).
    Returns (notes, number_of_splits_added).
    """
    grid = (60.0 / bpm) / subdivision
    onsets = []
    for w in whisper_words:
        chars = [c for c in w["word"].strip()
                 if not c.isspace() and c not in "，。！？、；：,.!?;:'\""]
        # A multi-character word shares one onset; spread its characters
        # evenly across the word span as approximate syllable onsets.
        span = max(w["end"] - w["start"], 0.0)
        for k in range(len(chars)):
            onsets.append(w["start"] + span * k / max(len(chars), 1))
    onsets.sort()

    result: list[dict] = []
    added = 0
    for note in quantized:
        inside = [t for t in onsets
                  if note["start"] - 0.12 <= t < note["end"] - 0.08]
        if len(inside) < 2 or note["end_units"] - note["start_units"] < 2:
            result.append(note)
            continue
        cut_units = sorted({int(round((t - first_beat) / grid)) - shift
                            for t in inside[1:]})
        cut_units = [u for u in cut_units
                     if note["start_units"] < u < note["end_units"]]
        # Keep cuts at least one grid unit apart and from both ends.
        kept: list[int] = []
        for u in cut_units:
            if (not kept or u - kept[-1] >= 1) and \
                    note["end_units"] - u >= 1 and u - note["start_units"] >= 1:
                kept.append(u)
        if not kept:
            result.append(note)
            continue
        bounds = [note["start_units"], *kept, note["end_units"]]
        for a, b in zip(bounds, bounds[1:]):
            piece = dict(note)
            piece["start_units"], piece["end_units"] = a, b
            piece["start"] = first_beat + (a + shift) * grid
            piece["end"] = first_beat + (b + shift) * grid
            piece["syllable_split"] = True
            result.append(piece)
        added += len(bounds) - 2
    return result, added




def search_lyrics_lrclib(track: str, artist: str = "") -> tuple[str, str]:
    """Search LRCLIB for lyric text (plain text only, timing ignored).

    Returns (lyrics_text, source_description). LRCLIB is a free lyrics
    database with a public API; entries usually include repeated
    sections, unlike short web versions. Synced timing is deliberately
    not used: placement comes from Whisper timing on the actual audio.
    """
    import json as _json
    import urllib.parse
    import urllib.request

    params = {"track_name": track}
    if artist:
        params["artist_name"] = artist
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url, headers={"User-Agent": "youtube-song-pipeline (personal use)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        results = _json.loads(resp.read().decode("utf-8"))
    candidates = []
    for r in results:
        plain = (r.get("plainLyrics") or "").strip()
        if not plain:
            continue
        score = 0
        if r.get("trackName", "").strip() == track.strip():
            score += 2
        if artist and artist in (r.get("artistName") or ""):
            score += 2
        # Prefer fuller versions (repeated sections included).
        score += min(len(plain), 2000) / 2000.0
        candidates.append((score, r, plain))
    if not candidates:
        raise SystemExit(f"No lyrics found on LRCLIB for {artist} {track}; "
                         "try --lyrics-url or --lyrics instead")
    candidates.sort(key=lambda c: -c[0])
    _score, best, plain = candidates[0]
    # Strip credit lines if present.
    lines = [ln for ln in plain.splitlines()
             if not re.match(r"^(作詞|作曲|編曲|製作|演唱)[:：]", ln.strip())]
    source = (f"LRCLIB: {best.get('artistName')} - {best.get('trackName')}"
              f" (id {best.get('id')})")
    return "\n".join(lines), source


# ----------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vocals", type=Path, help="Vocal/lead stem WAV")
    parser.add_argument("--accompaniment", type=Path, help="Accompaniment stem WAV for tempo/key")
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Output directory")
    parser.add_argument("--title", help="Song title for the score header")
    parser.add_argument("--key", help="Override key, e.g. C, G, Bb, Am")
    parser.add_argument("--tempo", type=float, help="Override tempo in BPM")
    parser.add_argument("--beats-per-measure", type=int, default=4)
    parser.add_argument("--subdivision", type=int, default=None, choices=(1, 2, 4),
                        help="Rhythm grid per beat: 2=eighth, 4=sixteenth. "
                             "Default: 4 when lyrics/Whisper timing are used "
                             "(lyric completeness first), otherwise 2")
    parser.add_argument("--min-note-ms", type=float, default=90.0,
                        help="Drop notes shorter than this (default: 90)")
    parser.add_argument("--fmin", type=float, default=65.0, help="Lowest melody pitch Hz")
    parser.add_argument("--fmax", type=float, default=1200.0, help="Highest melody pitch Hz")
    parser.add_argument("--lyrics-search",
                        help='Search LRCLIB for full lyric text, format '
                             '"歌手 歌名" or just "歌名" (text only)')
    parser.add_argument("--lyrics-url",
                        help="Lyrics page URL; text only is extracted, timing "
                             "still comes from --whisper-json")
    parser.add_argument("--whisper-json", type=Path,
                        help="Whisper word-timestamp JSON (whisper_lyrics.py); "
                             "used as the timing reference for lyric placement")
    parser.add_argument("--lyrics", type=Path,
                        help="Lyrics text file; characters are aligned to notes "
                             "and printed under them in the score image")
    parser.add_argument("--clean-jump", type=int, default=7,
                        help="Fragment cleaning: drop isolated one-grid notes jumping "
                             "more than this many semitones from both neighbours "
                             "(default 7; larger = looser, keeps more ornaments)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs")
    args = parser.parse_args()
    if args.subdivision is None:
        args.subdivision = 4 if (args.whisper_json or args.lyrics
                                 or args.lyrics_url or args.lyrics_search) else 2

    if not args.vocals.is_file():
        raise SystemExit(f"Vocal stem not found: {args.vocals}")
    title = args.title or args.vocals.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.vocals.stem
    outputs = {
        "jianpu_md": args.output_dir / f"{stem}_jianpu.md",
        "jianpu_svg": args.output_dir / f"{stem}_jianpu.svg",
        "jianpu_png": args.output_dir / f"{stem}_jianpu.png",
        "jianpu_pdf": args.output_dir / f"{stem}_jianpu.pdf",
        "notes_json": args.output_dir / f"{stem}_notes.json",
        "midi": args.output_dir / f"{stem}_melody.mid",
    }
    existing = [str(p) for p in outputs.values() if p.exists()]
    if existing and not args.force:
        raise SystemExit("Refusing to overwrite: " + ", ".join(existing) + " (use --force)")

    vocals, sr = load_wav_mono(args.vocals)
    hop = 512
    times, midi, conf = yin_track(vocals, sr, args.fmin, args.fmax, hop=hop)
    midi = clean_track(midi)
    pitch_offset = estimate_pitch_offset(midi, conf)
    if abs(pitch_offset) >= 0.08:
        midi = midi - pitch_offset
    else:
        pitch_offset = 0.0
    notes = segment_notes(times, midi, hop / sr, args.min_note_ms / 1000.0)
    if not notes:
        raise SystemExit("No melody notes detected; check the stem, pitch range, or volume.")
    # Drop short far-outlier notes: usually bass/bleed artefacts, not melody.
    median_midi = float(np.median([n["midi"] for n in notes]))
    notes = [n for n in notes
             if abs(n["midi"] - median_midi) <= 14 or (n["end"] - n["start"]) >= 0.4]

    analysis_audio, analysis_sr = vocals, sr
    if args.accompaniment and args.accompaniment.is_file():
        analysis_audio, analysis_sr = load_wav_mono(args.accompaniment)
    tempo_correction = None
    if args.tempo:
        bpm, first_beat = args.tempo, 0.0
        # still estimate beat phase at the given tempo
        _, first_beat = estimate_tempo(analysis_audio, analysis_sr, hop)
        # rescale phase into one beat of the given tempo
        first_beat = first_beat % (60.0 / bpm)
    else:
        bpm, first_beat = estimate_tempo(analysis_audio, analysis_sr, hop)
        bpm, tempo_correction = correct_tempo_octave(
            analysis_audio, analysis_sr, bpm, notes, hop)
        if tempo_correction:
            first_beat = beat_phase(analysis_audio, analysis_sr, bpm, hop)

    melody_hist = np.zeros(12)
    for note in notes:
        melody_hist[note["midi"] % 12] += note["end"] - note["start"]
    key_candidates = estimate_key(chroma_histogram(analysis_audio, analysis_sr), melody_hist,
                                  bass_chroma_histogram(analysis_audio, analysis_sr),
                                  phrase_final_hist(notes))
    if args.key:
        root, mode = parse_key(args.key)
        key_source = "user"
    else:
        root, mode = key_candidates[0]["root"], key_candidates[0]["mode"]
        key_source = "detected"
    # 簡譜 tonic: for minor keys use the relative major as 1=
    tonic_root = root if mode == "major" else (root + 3) % 12
    key_label = NOTE_NAMES[root] + ("m" if mode == "minor" else "")

    first_beat = refine_beat_phase(notes, bpm, first_beat, args.subdivision)
    downbeat = estimate_downbeat(analysis_audio, analysis_sr, bpm, first_beat,
                                 args.beats_per_measure, hop)
    triplet_groups = detect_triplets(notes, bpm, first_beat)
    quantized = quantize_notes(notes, bpm, first_beat, args.subdivision)
    # Rebase so the first note starts the score: absolute downbeat position
    # is unreliable for excerpts, and a long leading rest only hurts reading.
    shift = min(n["start_units"] for n in quantized)
    for note in quantized:
        note["start_units"] -= shift
        note["end_units"] -= shift
    whisper = None
    syllable_splits = 0
    if args.whisper_json:
        whisper = json.loads(args.whisper_json.read_text(encoding="utf-8"))
    quantized, clean_stats = clean_quantized(
        quantized, whisper.get("words", []) if whisper else None,
        bpm, first_beat, shift, args.subdivision, jump=args.clean_jump)
    if clean_stats["intro_dropped"] or clean_stats["fragment_dropped"]:
        print(f"碎音清理：開頭雜音 {clean_stats['intro_dropped']} 個、"
              f"孤立碎音 {clean_stats['fragment_dropped']} 個")
    if whisper:
        quantized, syllable_splits = split_notes_by_syllables(
            quantized, whisper.get("words", []), bpm, first_beat, shift,
            args.subdivision)
    measures = render_jianpu(quantized, args.subdivision, args.beats_per_measure, tonic_root)
    if syllable_splits:
        print(f"同音高切字：依 Whisper 逐字時間切出 {syllable_splits} 個額外音符"
              f"（音符共 {len(quantized)} 個）")

    voiced_ratio = float(np.mean(~np.isnan(midi))) if len(midi) else 0.0
    lines = [
        f"# {title}（簡譜草稿）",
        "",
        f"1={NOTE_NAMES[tonic_root]}　{args.beats_per_measure}/4　♩={bpm:.0f}",
    ]
    if mode == "minor":
        lines.append(f"（偵測為 {key_label} 小調，以關係大調 1={NOTE_NAMES[tonic_root]} 記譜）")
    lines += ["", "```text"]
    for i in range(0, len(measures), 4):
        lines.append(" | ".join(measures[i:i + 4]) + " |")
    lines += [
        "```",
        "",
        "記譜說明：`1_` 八分音符、`1__` 十六分音符、`1.` 附點、`1 -` 二分音符、"
        "`0` 休止符、`1'` 高八度、`1,` 低八度、`~` 連結線。",
        "",
        f"分析：調性 {key_label}（{key_source}）、速度 ♩={bpm:.1f}"
        + (f"（{tempo_correction}）" if tempo_correction else "") + "、"
        f"音符 {len(quantized)} 個、人聲幀比例 {voiced_ratio:.0%}。",
        "這是 AI 扒譜草稿，轉音、裝飾音與分離殘留可能造成多音或錯音，請對照原曲修正。",
    ]
    outputs["jianpu_md"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    lyric_map, lyric_stats = None, None
    lyrics_text = None
    lyrics_source = None
    if args.lyrics:
        if not args.lyrics.is_file():
            raise SystemExit(f"Lyrics file not found: {args.lyrics}")
        lyrics_text = args.lyrics.read_text(encoding="utf-8")
    elif args.lyrics_url:
        lyrics_text = fetch_lyrics_text(args.lyrics_url)
    elif args.lyrics_search:
        parts = args.lyrics_search.split(None, 1)
        artist, track = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
        lyrics_text, lyrics_source = search_lyrics_lrclib(track, artist)
        print(f"歌詞來源：{lyrics_source}")
    if lyrics_text is not None and args.whisper_json:
        # Combo: lyric text for the characters, Whisper for the timing.
        positions = []
        prev_tie = False
        for mi, measure in enumerate(measures):
            for ti, tok in enumerate(measure.split()):
                parsed = _parse_score_token(tok)
                if parsed["kind"] == "note" and parsed["deg"] != "0" and not prev_tie:
                    positions.append((mi, ti))
                prev_tie = parsed["tie"]
        note_times = [(mi, ti, note["start"])
                      for (mi, ti), note in zip(positions, quantized)]
        lyric_map, lyric_stats = align_lyrics_timed(
            measures, lyrics_text, whisper.get("words", []), note_times)
        lyric_stats["lyrics_source"] = str(args.lyrics or args.lyrics_url or lyrics_source)
    elif lyrics_text is not None:
        lyric_map, lyric_stats = align_lyrics(measures, lyrics_text)
        lyric_stats["method"] = "sequential (no whisper timing)"
    elif args.whisper_json:
        # No lyric text found anywhere: Whisper words are the lyrics.
        heard_text = "\n".join(seg["text"].strip()
                                for seg in whisper.get("segments", []))
        positions = []
        prev_tie = False
        for mi, measure in enumerate(measures):
            for ti, tok in enumerate(measure.split()):
                parsed = _parse_score_token(tok)
                if parsed["kind"] == "note" and parsed["deg"] != "0" and not prev_tie:
                    positions.append((mi, ti))
                prev_tie = parsed["tie"]
        note_times = [(mi, ti, note["start"])
                      for (mi, ti), note in zip(positions, quantized)]
        lyric_map, lyric_stats = align_lyrics_timed(
            measures, heard_text, whisper.get("words", []), note_times)
        lyric_stats["method"] = "whisper-only (no lyric text found)"
    repeats = detect_repeats(measures)
    outputs["jianpu_svg"].write_text(
        render_jianpu_svg(measures, title, NOTE_NAMES[tonic_root],
                          args.beats_per_measure, bpm, lyrics=lyric_map,
                          repeats=repeats),
        encoding="utf-8")
    # PNG is a convenience copy for sharing/printing; SVG is the source.
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(outputs["jianpu_svg"]),
                        str(outputs["jianpu_png"])],
                       check=False, capture_output=True)
    if not outputs["jianpu_png"].exists():
        del outputs["jianpu_png"]
    if ffmpeg and "jianpu_png" in outputs:
        if not write_pdf_from_png(outputs["jianpu_png"], outputs["jianpu_pdf"], ffmpeg):
            outputs.pop("jianpu_pdf", None)
    else:
        outputs.pop("jianpu_pdf", None)
    write_midi(outputs["midi"], quantized, args.subdivision, bpm)
    manifest = {
        "title": title,
        "vocals": str(args.vocals.resolve()),
        "accompaniment": str(args.accompaniment.resolve()) if args.accompaniment else None,
        "key": key_label,
        "key_source": key_source,
        "jianpu_tonic": NOTE_NAMES[tonic_root],
        "key_candidates": key_candidates[:3],
        "tempo_bpm": round(bpm, 2),
        "tempo_correction": tempo_correction,
        "pitch_offset_semitones": round(pitch_offset, 3),
        "syllable_splits": syllable_splits,
        "cleaning": clean_stats,
        "triplet_groups": triplet_groups,
        "repeats": {str(k + 1): v for k, v in repeats.items()},
        "lyrics": lyric_stats,
        # {"measure,token": char} so editors can rebuild the lyric layer
        # without re-running alignment.
        "lyric_map": ({f"{mi},{ti}": ch for (mi, ti), ch in lyric_map.items()}
                      if lyric_map else {}),
        "first_beat_seconds": round(first_beat, 3),
        "downbeat_seconds": round(downbeat, 3),
        "beats_per_measure": args.beats_per_measure,
        "subdivision": args.subdivision,
        "note_count": len(quantized),
        "voiced_ratio": round(voiced_ratio, 3),
        "measures": measures,
        "notes": [
            {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in n.items()},
             "name": NOTE_NAMES[n["midi"] % 12] + str(n["midi"] // 12 - 1)}
            for n in quantized
        ],
        "outputs": {k: str(v.resolve()) for k, v in outputs.items()},
        "status": "jianpu-draft-complete",
    }
    outputs["notes_json"].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Key: {key_label} (1={NOTE_NAMES[tonic_root]}), tempo: {bpm:.1f} BPM, notes: {len(quantized)}")
    for i in range(0, min(len(measures), 8), 4):
        print(" | ".join(measures[i:i + 4]) + " |")
    if lyric_stats:
        placed = lyric_stats.get("placed_units", lyric_stats.get("aligned_chars"))
        total = lyric_stats.get("lyric_units", lyric_stats.get("lyric_chars"))
        print(f"歌詞對齊（{lyric_stats.get('method', '')}）：{placed}/{total} 字"
              f"（音符 {lyric_stats['score_notes']} 個，"
              f"{lyric_stats['notes_without_lyric']} 個音無字＝轉音／碎音）")
    print(f"簡譜：{outputs['jianpu_md']}")
    print(f"簡譜圖：{outputs['jianpu_svg']}")
    if "jianpu_png" in outputs:
        print(f"簡譜 PNG：{outputs['jianpu_png']}")
    if "jianpu_pdf" in outputs:
        print(f"簡譜 PDF：{outputs['jianpu_pdf']}")
    if triplet_groups:
        print(f"三連音：偵測到 {triplet_groups} 組")
    if repeats:
        print("重複段落：" + "；".join(f"第{k + 1}小節{v}" for k, v in repeats.items()))
    print(f"MIDI：{outputs['midi']}")
    print(f"Notes JSON：{outputs['notes_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
