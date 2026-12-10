"""
Cleaning stage of the training pipeline.

Streams raw session telemetry, cleans each session via FeatureProcessor, and
saves each cleaned session for top-lap selection and downstream enrichment.
"""

import asyncio
import re
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.shared.telemetry import FeatureProcessor
from app.top_laps.model import _resolve_game
from training.pipelines.manifest.protection import normalise_session_ids

PLAYER_POSITION_COLUMNS = (
    "Graphics_player_pos_x",
    "Graphics_player_pos_y",
    "Graphics_player_pos_z",
)
CAR_POSITION_RE = re.compile(r"^Car_(\d+)_pos_([xyz])$")
MAX_ABS_TRACK_COORDINATE_M = 100_000.0
MAX_PLAYER_POSITION_JUMP_M = 500.0
MAX_PLAYER_POSITION_SPEED_MPS = 250.0
MAX_OPPONENT_POSITION_JUMP_M = 1_000.0
MAX_OPPONENT_DISTANCE_FROM_PLAYER_M = 20_000.0


def print_section_divider(title: str, width: int = 80) -> None:
    """Print a large console divider to visually separate log sections."""
    normalized_width = max(width, len(title) + 4)
    divider = "=" * normalized_width
    print(f"\n{divider}\n{title.center(normalized_width)}\n{divider}")


def _coordinate_invalid_mask(
    df: pd.DataFrame,
    columns: List[str],
    *,
    max_abs_coordinate: float = MAX_ABS_TRACK_COORDINATE_M,
) -> pd.Series:
    invalid = pd.Series(False, index=df.index)
    for col in columns:
        values = pd.to_numeric(df[col], errors="coerce")
        invalid |= (
            (~np.isfinite(values.to_numpy(dtype=float)))
            | (values.abs() > max_abs_coordinate)
        )
    return invalid


def _isolated_position_spike_mask(
    df: pd.DataFrame,
    columns: List[str],
    *,
    max_jump_m: float,
    max_speed_mps: Optional[float] = None,
) -> pd.Series:
    if len(df) < 3 or len(columns) < 2:
        return pd.Series(False, index=df.index)

    coords = df[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    finite_rows = np.isfinite(coords).all(axis=1)

    prev_jump = np.zeros(len(df), dtype=bool)
    next_jump = np.zeros(len(df), dtype=bool)

    prev_delta = coords[1:] - coords[:-1]
    prev_distance = np.linalg.norm(prev_delta, axis=1)
    finite_prev = finite_rows[1:] & finite_rows[:-1]
    prev_jump[1:] = finite_prev & (prev_distance > max_jump_m)
    next_jump[:-1] = prev_jump[1:]

    if max_speed_mps is not None and "Graphics_current_time" in df.columns:
        time_values = pd.to_numeric(
            df["Graphics_current_time"],
            errors="coerce",
        ).to_numpy(dtype=float)
        time_delta_s = (time_values[1:] - time_values[:-1]) / 1000.0
        valid_time_delta = np.isfinite(time_delta_s) & (time_delta_s > 0.0)

        speed_bad = np.zeros(len(df), dtype=bool)
        speeds = np.divide(
            prev_distance,
            time_delta_s,
            out=np.zeros_like(prev_distance),
            where=valid_time_delta,
        )
        speed_bad[1:] = finite_prev & valid_time_delta & (speeds > max_speed_mps)

        speed_bad_next = np.zeros(len(df), dtype=bool)
        speed_bad_next[:-1] = speed_bad[1:]
        prev_jump |= speed_bad
        next_jump |= speed_bad_next

    return pd.Series(prev_jump & next_jump, index=df.index)


def _car_position_slots(df: pd.DataFrame) -> Dict[int, List[str]]:
    slots: Dict[int, List[str]] = {}
    for col in df.columns:
        match = CAR_POSITION_RE.match(str(col))
        if not match:
            continue
        slot = int(match.group(1))
        slots.setdefault(slot, []).append(col)
    return slots


def _clean_position_anomalies(df: pd.DataFrame, context: str = "") -> pd.DataFrame:
    """Remove impossible player samples and clear impossible opponent slots."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    cleaned = df.copy()
    player_columns = [col for col in PLAYER_POSITION_COLUMNS if col in cleaned.columns]
    car_slots = _car_position_slots(cleaned)
    position_columns = player_columns + [
        col for columns in car_slots.values() for col in columns
    ]

    for col in position_columns:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    label = f" ({context})" if context else ""

    if player_columns:
        player_invalid = _coordinate_invalid_mask(cleaned, player_columns)
        player_spikes = _isolated_position_spike_mask(
            cleaned,
            player_columns,
            max_jump_m=MAX_PLAYER_POSITION_JUMP_M,
            max_speed_mps=MAX_PLAYER_POSITION_SPEED_MPS,
        )
        rows_to_drop = player_invalid | player_spikes
        if rows_to_drop.any():
            count = int(rows_to_drop.sum())
            print(
                "[WARNING] Removed "
                f"{count} telemetry rows with invalid/anomalous player positions{label}"
            )
            cleaned = cleaned.loc[~rows_to_drop].copy()

    if cleaned.empty:
        return cleaned.reset_index(drop=True)

    player_xy_available = {
        "Graphics_player_pos_x",
        "Graphics_player_pos_y",
    }.issubset(cleaned.columns)
    opponent_samples_cleared = 0

    for slot, columns in car_slots.items():
        available_columns = [col for col in columns if col in cleaned.columns]
        if not available_columns:
            continue

        bad_mask = _coordinate_invalid_mask(cleaned, available_columns)
        bad_mask |= _isolated_position_spike_mask(
            cleaned,
            available_columns,
            max_jump_m=MAX_OPPONENT_POSITION_JUMP_M,
        )

        x_col = f"Car_{slot}_pos_x"
        y_col = f"Car_{slot}_pos_y"
        if player_xy_available and x_col in cleaned.columns and y_col in cleaned.columns:
            ox = pd.to_numeric(cleaned[x_col], errors="coerce").to_numpy(dtype=float)
            oy = pd.to_numeric(cleaned[y_col], errors="coerce").to_numpy(dtype=float)
            px = pd.to_numeric(
                cleaned["Graphics_player_pos_x"],
                errors="coerce",
            ).to_numpy(dtype=float)
            py = pd.to_numeric(
                cleaned["Graphics_player_pos_y"],
                errors="coerce",
            ).to_numpy(dtype=float)
            active = (
                ((ox != 0.0) | (oy != 0.0))
                & np.isfinite(ox)
                & np.isfinite(oy)
            )
            player_finite = np.isfinite(px) & np.isfinite(py)
            distance = np.sqrt((ox - px) ** 2 + (oy - py) ** 2)
            bad_mask |= pd.Series(
                active
                & player_finite
                & np.isfinite(distance)
                & (distance > MAX_OPPONENT_DISTANCE_FROM_PLAYER_M),
                index=cleaned.index,
            )

        if bad_mask.any():
            row_count = int(bad_mask.sum())
            opponent_samples_cleared += row_count
            cleaned.loc[bad_mask, available_columns] = 0.0

    if opponent_samples_cleared:
        print(
            "[WARNING] Cleared "
            f"{opponent_samples_cleared} anomalous opponent position samples{label}"
        )

    return cleaned.reset_index(drop=True)


async def process_lap_sessions_efficiently(
    session_data_cache_key: str,
    *,
    telemetry_store,
    top_lap_reference_feature_names: List[str],
    processed_sessions_cache_key: str,
    telemetry_time_gap_ms: int = 100,
    protected_session_ids: Optional[Iterable[Any]] = None,
    max_workers: int = 4,
) -> None:
    """Clean and save complete sessions while keeping the worker queue bounded."""
    if max_workers < 1:
        raise ValueError("Workers must be at least 1")
    print(f"[INFO] Cleaning telemetry with {max_workers} worker(s)")

    protected = normalise_session_ids(protected_session_ids)
    sessions_seen = 0
    sessions_skipped = 0
    sessions_saved = 0

    def save_result(result):
        nonlocal sessions_saved
        records, error, session_id = result
        if error is not None:
            print(f"[WARNING] Session {session_id} processing failed: {error}")
            return
        if not records:
            return
        if not telemetry_store.save_document(processed_sessions_cache_key, session_id, records):
            raise RuntimeError(f"Failed to save cleaned session {session_id}")
        sessions_saved += 1
        print(f"[INFO] Saved cleaned session {session_id} ({len(records)} records)")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        pending = set()
        for records, session_id in telemetry_store.iter_documents(session_data_cache_key, include_ids=True):
            sessions_seen += 1
            if session_id in protected:
                sessions_skipped += 1
                continue
            pending.add(asyncio.wrap_future(executor.submit(
                process_single_session,
                records,
                session_id,
                top_lap_reference_feature_names,
                telemetry_time_gap_ms,
            )))
            if len(pending) >= max_workers:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for future in done:
                    save_result(future.result())

        for future in asyncio.as_completed(pending):
            save_result(await future)

    if not sessions_seen:
        raise ValueError(f"No sessions found in {session_data_cache_key}")
    if sessions_skipped == sessions_seen:
        print("[INFO] No unprotected sessions were available for processing.")
        return
    if not sessions_saved:
        raise ValueError("No cleaned session data saved for transformer training")
    print(f"[SUCCESS] Saved {sessions_saved} cleaned sessions and skipped {sessions_skipped} protected sessions")


def process_single_session(
    records: List[Dict[str, Any]],
    session_id: str,
    features: List[str],
    telemetry_time_gap_ms: int,
) -> Tuple[List[Dict[str, Any]], Optional[Exception], str]:
    """Clean a session in a worker without selecting or enriching laps."""
    print(f"[DEBUG] Cleaning session {session_id} ({len(records)} records)")

    try:
        telemetry_df = pd.DataFrame([
            record for record in records if record.get("available") is not False
        ])

        if telemetry_df.empty:
            return [], None, session_id

        game = _resolve_game(None, telemetry_df.iloc[0].to_dict())
        processor = FeatureProcessor(telemetry_df)
        processed_df = processor.general_cleaning_for_analysis()
        processed_df = _clean_position_anomalies(
            processed_df,
            context=f"session {session_id}",
        )
        processor.df = processed_df

        if processed_df.empty:
            return [], None, session_id

        stripped_session_df = processor.strip_dataframe_by_time_gap(processed_df, telemetry_time_gap_ms)
        stripped_session_df = _clean_position_anomalies(
            stripped_session_df,
            context=f"session {session_id} downsampled",
        )

        if stripped_session_df.empty:
            return [], None, session_id

        filtered_session_df = processor.filter_features_by_list(stripped_session_df, features)
        filtered_session_df = filtered_session_df.reset_index(drop=True)

        if filtered_session_df.empty:
            return [], None, session_id

        filtered_session_df["game_recorded_from"] = game
        return filtered_session_df.to_dict("records"), None, session_id

    except Exception as e:
        return [], e, session_id
