from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import miditoolkit
import pandas as pd
import torch
from miditoolkit import MidiFile
from miditoolkit import Note

from .config import ROOT


def _one_hot(index: Optional[int], size: int) -> list[bool]:
    """
    Build a one-hot boolean vector.

    Args:
        - index (Optional[int]): Active index. If ``None`` or invalid, all values remain ``False``.
        - size (int): Output vector size.

    Returns:
        - list[bool]: Boolean one-hot vector.
    """
    vec = [False] * size
    if index is not None and 0 <= index < size:
        vec[index] = True
    return vec


def _extract_first_tempo(midi: MidiFile) -> float:
    """
    Extract the first available tempo from a MIDI file.

    Args:
        - midi (MidiFile): MIDI file object.

    Returns:
        - float: First tempo in BPM. If no tempo change is available, ``120.0`` is returned.
    """
    if midi.tempo_changes:
        return float(midi.tempo_changes[0].tempo)
    return 120.0


def _tempo_to_bools(bpm: float) -> tuple[bool, bool, bool]:
    """
    Convert a BPM value into three tempo bins.

    Args:
        - bpm (float): Tempo in beats per minute.

    Returns:
        - tuple containing:
            - Low tempo (bool)
            - Mid tempo (bool)
            - High tempo (bool)
    """
    low_tempo = bpm < 90
    mid_tempo = 90 <= bpm < 140
    high_tempo = bpm >= 140
    return low_tempo, mid_tempo, high_tempo


def _extract_first_time_signature(midi: MidiFile) -> tuple[int, int]:
    """
    Return the first time signature.

    Args:
        midi: MidiFile object.

    Returns:
        - (numerator, denominator)
        - Fallback: 4/4
    """
    if midi.time_signature_changes:
        ts = midi.time_signature_changes[0]
        return ts.numerator, ts.denominator
    return 4, 4


def _bin_num_instruments(n: int) -> tuple[bool, bool, bool]:
    """
    Bin the number of instruments into coarse ensemble categories.

    Args:
        - n (int): Number of instruments in the MIDI file.

    Returns:
        - tuple containing:
            - Solo instrument (bool)
            - Small ensemble, 2 to 4 instruments (bool)
            - Large ensemble, 5 or more instruments (bool)
    """
    return (
        n == 1,
        2 <= n <= 4,
        n >= 5,
    )


def _bin_total_notes(n: int) -> tuple[bool, bool, bool]:
    """
    Bin the total note count into coarse sequence-length categories.

    Args:
        - n (int): Total number of notes.

    Returns:
        - tuple containing:
            - Short piece (bool)
            - Medium-length piece (bool)
            - Long piece (bool)
    """
    return (
        n < 200,
        200 <= n < 1000,
        n >= 1000,
    )


PITCH_CLASS_TO_INT = {
    "C": 0,
    "C#": 1, "Db": 1, "D-": 1,
    "D": 2,
    "D#": 3, "Eb": 3, "E-": 3,
    "E": 4,
    "F": 5,
    "F#": 6, "Gb": 6, "G-": 6,
    "G": 7,
    "G#": 8, "Ab": 8, "A-": 8,
    "A": 9,
    "A#": 10, "Bb": 10, "B-": 10,
    "B": 11,
}


def _normalize_mode(mode: Optional[str]) -> Optional[str]:
    """
    Normalize a textual mode label to a canonical form.

    Args:
        - mode (Optional[str]): Raw mode string.

    Returns:
        - Optional[str]: ``major``, ``minor``, ``other``, or ``None`` if unavailable.
    """
    if mode is None:
        return None
    mode = mode.strip().lower()
    if mode in {"major", "maj"}:
        return "major"
    if mode in {"minor", "min"}:
        return "minor"
    return "other"


def _normalize_tonic(tonic: Optional[str]) -> Optional[int]:
    """
    Normalize a tonic name to a pitch-class index.

    Args:
        - tonic (Optional[str]): Raw tonic string such as ``C`` or ``Bb``.

    Returns:
        - Optional[int]: Pitch-class index in ``[0, 11]``, or ``None`` if unknown.
    """
    if tonic is None:
        return None
    tonic = tonic.strip()
    return PITCH_CLASS_TO_INT.get(tonic)


def _read_key_from_midi_metadata(midi: MidiFile) -> dict | None:
    """
    Try to read the key signature directly from MIDI metadata.

    Returns:
        {"tonic_pc": int, "mode": str, "source": "midi_metadata"}
        or None if unavailable.
    """
    if not hasattr(midi, "key_signature_changes") or not midi.key_signature_changes:
        return None

    try:
        ks = midi.key_signature_changes[0]

        # The attribute name may vary depending on the library version.
        key_name = getattr(ks, "key_name", None)

        if key_name is None:
            return None

        # Expected examples: "A minor", "C major", etc.
        parts = key_name.strip().split()
        if len(parts) < 2:
            return None

        tonic = parts[0]
        mode = parts[1]

        tonic_pc = _normalize_tonic(tonic)
        mode = _normalize_mode(mode)

        if tonic_pc is None or mode is None:
            return None

        return {
            "tonic_pc": tonic_pc,
            "mode": mode,
            "source": "midi_metadata",
        }
    except Exception:
        return None


def _key_to_one_hot(key_info: dict) -> tuple[list[bool], list[bool]]:
    """
    Convert a key description into tonality and modality one-hot vectors.

    Args:
        - key_info (dict): Dictionary containing at least ``tonic_pc`` and ``mode``.

    Returns:
        - tuple containing:
            - list[bool]: Tonality one-hot vector over the 12 pitch classes.
            - list[bool]: Modality one-hot vector over ``major``, ``minor``, and ``other``.
    """
    tonic_pc = key_info["tonic_pc"]
    mode = key_info["mode"]

    tonality_one_hot = _one_hot(tonic_pc, 12)

    if mode == "major":
        modality_one_hot = [True, False, False]
    elif mode == "minor":
        modality_one_hot = [False, True, False]
    else:
        modality_one_hot = [False, False, True]

    return tonality_one_hot, modality_one_hot


def _infer_tonality(midi: MidiFile) -> tuple[list[bool], list[bool], str]:
    """
    Infer the tonality and modality of a MIDI file.

    Args:
        - midi (MidiFile): MIDI file object.

    Returns:
        - tuple containing:
            - tonality_one_hot (list[bool]): One-hot vector over
              ``[C, C#, D, D#, E, F, F#, G, G#, A, A#, B]``.
            - modality_one_hot (list[bool]): One-hot vector over
              ``[major, minor, other]``.
            - source (str): Source of the estimate, one of
              ``midi_metadata``, ``fast_inference``, or ``unknown``.
    """
    midi_key = _read_key_from_midi_metadata(midi)
    if midi_key is not None:
        tonality_one_hot, modality_one_hot = _key_to_one_hot(midi_key)
        return tonality_one_hot, modality_one_hot, "midi_metadata"

    fast_key = _infer_key_fast(midi)
    if fast_key is not None:
        tonality_one_hot, modality_one_hot = _key_to_one_hot(fast_key)
        return tonality_one_hot, modality_one_hot, "fast_inference"

    return [False] * 12, [False, False, True], "unknown"


def _infer_key_fast(midi: MidiFile) -> dict | None:
    """
    Infer a rough key from pitch-class statistics when metadata is unavailable.

    Args:
        - midi (MidiFile): MIDI file object.

    Returns:
        - dict | None: Estimated key dictionary with ``tonic_pc`` and ``mode``,
          or ``None`` if no valid pitched notes are found.
    """
    pitch_class_counts = [0] * 12

    for inst in midi.instruments:
        if inst.is_drum:
            continue
        for note in inst.notes:
            if note.end <= note.start:
                continue
            pitch_class = int(note.pitch) % 12
            duration = max(1, int(note.end - note.start))
            pitch_class_counts[pitch_class] += duration

    total = sum(pitch_class_counts)
    if total == 0:
        return None

    tonic_pc = max(range(12), key=lambda i: pitch_class_counts[i])

    major_third = (tonic_pc + 4) % 12
    minor_third = (tonic_pc + 3) % 12

    if pitch_class_counts[major_third] > pitch_class_counts[minor_third]:
        mode = "major"
    elif pitch_class_counts[minor_third] > pitch_class_counts[major_third]:
        mode = "minor"
    else:
        mode = "other"

    return {
        "tonic_pc": tonic_pc,
        "mode": mode,
        "source": "fast_inference",
    }

def _get_midi(path: str) -> miditoolkit.MidiFile:
    """
    Load a MIDI file from the given path.

    Args:
        path (str): Path to the MIDI file.

    Returns:
        miditoolkit.MidiFile: Loaded MIDI object.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be parsed as MIDI.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(f"MIDI file not found: {path}")

    try:
        midi = miditoolkit.MidiFile(path)
    except Exception as exc:
        raise ValueError(f"Error loading MIDI file: {exc}")

    return midi



def get_global_info(midi: MidiFile) -> tuple:
    """
    Extract global information from a MIDI file.

    Args:
        - midi (MidiFile): The MIDI file object to extract information from.

    Returns:
        - tuple containing:
            - Low tempo (bool)
            - Mid tempo (bool)
            - 4/4 time signature (bool)
            - 3/4 time signature (bool)
            - Number of instruments tuple(bool, bool, bool)
            - Total number of notes tuple(bool, bool, bool) 
            - It has drums (bool)
            - Tonality (list[bool]): one-hot for
              [C, C#, D, D#, E, F, F#, G, G#, A, A#, B]
            - Modality (list[bool]): one-hot for
              [major, minor, other]
    """
    tempo_bpm = _extract_first_tempo(midi)
    low_tempo, mid_tempo, high_tempo = _tempo_to_bools(tempo_bpm)

    numerator, denominator = _extract_first_time_signature(midi)
    is_4_4 = (numerator == 4 and denominator == 4)
    is_3_4 = (numerator == 3 and denominator == 4)

    n_instruments = len(midi.instruments)
    bin_n_ins = _bin_num_instruments(n_instruments)
    total_notes = sum(len(inst.notes) for inst in midi.instruments)
    bin_total_n = _bin_total_notes(total_notes)

    has_drums = any(inst.is_drum for inst in midi.instruments)
    tonality_one_hot, modality_one_hot, _ = _infer_tonality(midi)

    return (
        low_tempo,
        mid_tempo,
        is_4_4,
        is_3_4,
        *bin_n_ins,
        *bin_total_n,
        has_drums,
        *tonality_one_hot,
        *modality_one_hot,
    )


def get_token(
    note: Note,
    ticks_per_beat: int,
    beats_per_bar: int,
    position_resolution: int = 16,
) -> tuple[int, int, int, int, int, int]:
    """
    Extract a quantized local token from a MIDI note.

    Args:
        - note (Note): The note object to extract information from.
        - ticks_per_beat (int): MIDI ticks per beat, needed to calculate position and
          duration in musical time.
        - beats_per_bar (int): Number of beats per bar, needed to calculate position in bar.
        - position_resolution (int): How many discrete positions to quantize within a bar.

    Returns:
        - tuple containing:
            - bar (int): The bar number the note starts in.
            - position (int): The quantized position within the bar (0 to position_resolution-1).
            - duration (int): The quantized duration in terms of position_resolution units.
            - pitch_class (int): The pitch class (0-11) of the note.
            - pitch_octave (int): The octave number of the note.
            - velocity_bin (int): The quantized velocity bin index.
    """
    ticks_per_bar = ticks_per_beat * beats_per_bar

    bar = note.start // ticks_per_bar

    pos_in_bar_ticks = note.start % ticks_per_bar
    position = int((pos_in_bar_ticks / ticks_per_bar) * position_resolution)
    position = min(position, position_resolution - 1)

    duration_ticks = max(1, note.end - note.start)
    duration = int(round((duration_ticks / ticks_per_bar) * position_resolution))
    duration = max(1, duration)

    pitch = int(note.pitch)
    velocity = int(note.velocity)
    pitch_class, pitch_octave = _encode_pitch(pitch)

    return (
        bar,
        position,
        duration,
        pitch_class,
        pitch_octave,
        int(velocity),
    )


def _encode_pitch(pitch: int) -> tuple[int, int]:
    """
    Encode a MIDI pitch into pitch class and octave.

    Args:
        - pitch (int): MIDI pitch number in ``[0, 127]``.

    Returns:
        - tuple containing:
            - pitch_class (int): Value in ``[0, 11]``.
            - octave (int): Octave number.
    """
    pitch_class = pitch % 12
    octave = pitch // 12
    return pitch_class, octave


def clean_notes(notes: list[Note]) -> list[Note]:
    """
    Cleans the notes by:
        - Removing notes with non-positive duration
        - Clipping pitch to 0-127 and velocity to 1-127
        - Removing duplicate notes (same start, end, pitch, velocity)
    Args:
        - notes (list[Note]): List of note objects to clean.

    Returns:
        - list[Note]: Cleaned list of note objects.
    """
    cleaned = []
    seen = set()

    for note in notes:
        if note.end <= note.start:
            continue

        pitch = min(max(int(note.pitch), 0), 127)
        velocity = min(max(int(note.velocity), 1), 127)
        start = int(note.start)
        end = int(note.end)

        key = (start, end, pitch, velocity)
        if key in seen:
            continue
        seen.add(key)

        cleaned.append(
            Note(
                velocity=velocity,
                pitch=pitch,
                start=start,
                end=end,
            )
        )

    return cleaned

def tokenize(midi_path: str) -> tuple[list, list]:
    """
    Tokenize a MIDI file into:
        - global_info
        - local_tokens

    Args:
        - midi_path (str): Path to the MIDI file.

    Returns:
        - tuple containing:
            - global_info (tuple): Extracted global symbolic descriptors.
            - local_tokens (list): List of local note tokens.
    """
    midi = _get_midi(midi_path)

    global_info = get_global_info(midi)

    numerator, _ = _extract_first_time_signature(midi)
    beats_per_bar = numerator  # 4/4 -> 4, 3/4 -> 3

    ticks_per_beat = midi.ticks_per_beat

    local_tokens = []

    for inst in midi.instruments:
        if inst.is_drum:
            continue

        notes_cleaned = clean_notes(inst.notes)

        for note in notes_cleaned:
            token = get_token(
                note=note,
                ticks_per_beat=ticks_per_beat,
                beats_per_bar=beats_per_bar,
                position_resolution=16,
            )
            local_tokens.append(token)

    local_tokens.sort(key=lambda x: (x[0], x[1], x[3]))

    return global_info, local_tokens


def tokenize_dataset(data_path: str, json_path: str) -> None:
    """
    Tokenize all MIDI files in a dataset split and save the exported artifacts.

    Args:
        - data_path (str): Output directory where tokenized metadata and token files are stored.
        - json_path (str): Path to the split JSON file describing the songs to tokenize.

    Returns:
        - None.

    The exported files are:
        - ``metadata.parquet`` with global information for each song.
        - ``tokens/*.pt`` files containing the local token tensor for each song.
    """
    output_dir = Path(data_path)
    tokens_dir = output_dir / "tokens"

    output_dir.mkdir(parents=True, exist_ok=True)
    tokens_dir.mkdir(parents=True, exist_ok=True)

    metadata_columns = [
        "song_id",
        "midi_path",
        "tokens_path",
        "n_tokens",
        "low_tempo",
        "mid_tempo",
        "is_4_4",
        "is_3_4",
        "n_instruments_1",
        "n_instruments_2_4",
        "n_instruments_5_plus",
        "n_notes_low",
        "n_notes_mid",
        "n_notes_high",
        "has_drums",
        "tonality_C",
        "tonality_Csharp",
        "tonality_D",
        "tonality_Dsharp",
        "tonality_E",
        "tonality_F",
        "tonality_Fsharp",
        "tonality_G",
        "tonality_Gsharp",
        "tonality_A",
        "tonality_Asharp",
        "tonality_B",
        "mode_major",
        "mode_minor",
        "mode_other",
    ]

    rows: list[dict[str, object]] = []

    with open(json_path, "r", encoding="utf-8") as f:
        songs = json.load(f)

    for song in songs:
        midi_rel_path = str(song["music_symbolic_file_name"])
        midi_path = ROOT / midi_rel_path

        # Use the base filename without extension: "8043.mid" -> "8043".
        song_id = Path(midi_path).stem

        global_info, local_tokens = tokenize(midi_path)

        if len(global_info) != len(metadata_columns) - 4:
            raise ValueError(
                f"Expected global_info with length 27, got {len(global_info)} "
                f"for song_id={song_id}"
            )

        local_tokens_tensor = torch.tensor(local_tokens, dtype=torch.long)

        token_file = tokens_dir / f"{song_id}.pt"
        torch.save(
            {
                "input_ids": local_tokens_tensor,
                "length": int(local_tokens_tensor.size(0)),
            },
            token_file,
        )

        row = dict(zip(metadata_columns[4:], global_info))
        row.update(
            {
                "song_id": song_id,
                "midi_path": str(midi_path),
                "tokens_path": str(token_file),
                "n_tokens": int(local_tokens_tensor.size(0)),
            }
        )
        rows.append(row)

    metadata_df = pd.DataFrame(rows, columns=metadata_columns)
    metadata_df.to_parquet(output_dir / "metadata.parquet", index=False)
