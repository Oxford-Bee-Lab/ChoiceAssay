"""Tests for the novice-facing ETL v2 pipeline in src/choice_assay/etl2."""

import sys
from pathlib import Path

import pandas as pd
import pytest

ETL2_DIR = Path(__file__).resolve().parents[1] / "src" / "choice_assay" / "etl2"
sys.path.insert(0, str(ETL2_DIR))

import feeding_rules as fr
import pipeline as ca

pytestmark = pytest.mark.unittest

DEVICES = pd.DataFrame({"device_id": ["aaaaaaaaaaaa", "bbbbbbbbbbbb"], "device_name": ["RPi-1", "RPi-2"]})
HEADER = "subject_id,device,start_utc,end_utc,left_tube,right_tube,exclude,colony\n"


def write_subjects(tmp_path: Path, rows: str) -> Path:
    p = tmp_path / "subjects.csv"
    p.write_text(HEADER + rows, encoding="utf-8-sig")  # with a BOM, like Excel
    return p


def test_load_subjects_accepts_names_ids_and_uk_dates(tmp_path):
    p = write_subjects(
        tmp_path,
        "S1,RPi-1,2026-07-29 12:00,2026-07-30 12:00,sucrose,caffeine,,MY1\n"
        "S2,BB:BB:BB:BB:BB:BB,29/07/2026 12:00,30/07/2026 12:00,caffeine,sucrose,yes,MY1\n"
        ",,,,,,,\n",  # blank row left by Excel
    )
    s = ca.load_subjects(p, DEVICES)
    assert list(s["device_id"]) == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]
    assert list(s["device_name"]) == ["RPi-1", "RPi-2"]
    assert list(s["exclude"]) == [False, True]
    assert s["start_utc"].iloc[1] == pd.Timestamp("2026-07-29 12:00", tz="UTC")
    assert "colony" in s.columns


def test_load_subjects_reports_all_problems_with_row_numbers(tmp_path):
    p = write_subjects(
        tmp_path,
        "EXAMPLE-1,RPi-1,2026-07-29 12:00,2026-07-30 12:00,a,b,,\n"
        "S2,RPi-9,2026-07-29 12:00,2026-07-30 12:00,a,b,,\n"
        "S3,RPi-1,29-07-2026,2026-07-30 12:00,a,b,maybe,\n"
        "S4,RPi-2,2026-07-30 12:00,2026-07-29 12:00,a,,,\n"
        "S4,RPi-2,2026-08-01 12:00,2026-08-02 12:00,a,b,,\n",
    )
    with pytest.raises(ca.ChoiceAssayError) as e:
        ca.load_subjects(p, DEVICES)
    msg = str(e.value)
    assert "row 2: this is an example row" in msg
    assert "row 3: device 'RPi-9'" in msg
    assert "row 4: start_utc '29-07-2026'" in msg
    assert "row 4: exclude 'maybe'" in msg
    assert "row 5: end_utc" in msg
    assert "row 5: 'right_tube' is blank" in msg
    assert "subject_id 'S4' is used more than once" in msg


def test_load_subjects_rejects_overlaps(tmp_path):
    p = write_subjects(
        tmp_path,
        "S1,RPi-1,2026-07-29 12:00,2026-07-30 12:00,a,b,,\n"
        "S2,RPi-1,2026-07-30 11:00,2026-07-31 12:00,a,b,,\n",
    )
    with pytest.raises(ca.ChoiceAssayError, match="'S1' and 'S2' overlap"):
        ca.load_subjects(p, DEVICES)


def test_missing_subjects_file_says_to_copy_template(tmp_path):
    with pytest.raises(ca.ChoiceAssayError, match=r"subjects_template\.csv"):
        ca.load_subjects(tmp_path / "subjects.csv", DEVICES)


def make_frame(device: str, time: str, prob_x: float, conf: float, frame_index: int) -> dict[str, object]:
    return {
        "device_id": device, "source_filename": "v.mp4", "frame_index": frame_index,
        "frame_start_time": pd.Timestamp(time, tz="UTC"),
        "Tube_prob_x": prob_x, "Tube_prob_y": 300.0, "Tube_prob_conf": conf,
        "End_prob_x": 0.0, "End_prob_y": 0.0, "End_prob_conf": 0.0,
        "L_tube_x": 200.0, "L_tube_y": 300.0, "L_tube_conf": 0.9,
        "R_tube_x": 600.0, "R_tube_y": 300.0, "R_tube_conf": 0.9,
    }  # fmt: skip


def test_damaged_journal_rows_are_skipped(tmp_path):
    """A repeated header line or a stray text value must not turn numeric columns into text."""
    subjects = ca.load_subjects(
        write_subjects(tmp_path, "S1,RPi-1,2026-07-29 12:00,2026-07-29 13:00,sucrose,caffeine,,\n"), DEVICES
    )
    df = pd.DataFrame([make_frame("aaaaaaaaaaaa", f"2026-07-29 12:00:0{i}", 210, 0.9, i) for i in range(4)])
    df["frame_start_time"] = df["frame_start_time"].astype(str)
    df["extra_column"] = "ignored"
    lines = df.to_csv(index=False).splitlines()
    lines.insert(3, lines[0])  # header repeated part-way through the file
    lines[-1] = lines[-1].replace("0.9", "oops", 1)  # garbage in a numeric column
    lines.append("")  # blank line at the end
    journals = tmp_path / "journals"
    journals.mkdir()
    (journals / "V3_CAPOSE_aaaaaaaaaaaa_20260729.csv").write_text("\n".join(lines))

    frames = ca.load_frames(subjects, journals, days_after=7)
    assert len(frames) == 3
    assert pd.api.types.is_float_dtype(frames["L_tube_conf"])
    fr.classify_frames(frames, fr.FeedingRules())  # the call that failed with "'>=' not supported"


def test_end_to_end_feeding_logic(tmp_path):
    p = write_subjects(
        tmp_path,
        "S1,RPi-1,2026-07-29 12:00,2026-07-29 13:00,sucrose,caffeine,,\n"
        "S2,RPi-1,2026-07-29 13:00,2026-07-29 14:00,caffeine,sucrose,,\n"
        "S3,RPi-2,2026-07-29 12:00,2026-07-29 13:00,sucrose,caffeine,,\n",  # no data
    )
    subjects = ca.load_subjects(p, DEVICES)
    rows = []
    # S1, left tube: 3 consecutive feeding seconds, then a 10s gap, then 1 more -> 4 seconds, 2 bouts
    for sec in (0, 1, 2, 13):
        rows += [make_frame("aaaaaaaaaaaa", f"2026-07-29 12:00:{sec:02d}.{ms}", 210, 0.9, sec * 10 + i)
                 for i, ms in enumerate((100, 500))]  # fmt: skip
    # S1, right tube: confidence sum 0.8 < 1.5 -> not feeding
    rows += [make_frame("aaaaaaaaaaaa", "2026-07-29 12:30:00.1", 590, 0.4, 900),
             make_frame("aaaaaaaaaaaa", "2026-07-29 12:30:00.6", 590, 0.4, 901)]  # fmt: skip
    # S1: proboscis far from any tube -> doesn't count
    rows += [make_frame("aaaaaaaaaaaa", "2026-07-29 12:40:00", 400, 0.99, 950)]
    # Exactly at 13:00 -> belongs to S2 (start <= t < end); right tube = sucrose for S2
    rows += [make_frame("aaaaaaaaaaaa", f"2026-07-29 13:00:00.{ms}", 590, 0.9, 1000 + ms) for ms in (1, 5)]
    # Outside every window
    rows += [make_frame("aaaaaaaaaaaa", "2026-07-29 15:00:00", 210, 0.9, 2000)]

    journals = tmp_path / "journals"
    journals.mkdir()
    df = pd.DataFrame(rows)
    df["frame_start_time"] = df["frame_start_time"].dt.strftime("%Y-%m-%d %H:%M:%S.%f+00:00")
    df.to_csv(journals / "V3_CAPOSE_aaaaaaaaaaaa_20260729.csv", index=False)
    df.to_csv(journals / "V3_CAPOSE_aaaaaaaaaaaa_20260730.csv", index=False)  # duplicate rows are removed
    (journals / "V3_CAPOSE_aaaaaaaaaaaa_20250101.csv").write_text("not needed")  # wrong date, ignored

    rules = fr.FeedingRules()
    frames = ca.load_frames(subjects, journals, days_after=7)
    assert len(frames) == len(rows) - 1
    frames = ca.add_tube_contents(fr.classify_frames(frames, rules))
    seconds = fr.feeding_seconds(frames, rules)
    bouts = fr.feeding_bouts(seconds, rules)
    by_subject, by_tube = ca.summarise(subjects, frames, seconds, bouts, rules.max_bad_tube_frames)

    s = by_subject.set_index("subject_id")
    assert s.loc["S1", "left_feeding_seconds"] == 4
    assert s.loc["S1", "right_feeding_seconds"] == 0
    assert s.loc["S1", "left_preference"] == 1.0
    assert s.loc["S2", "right_feeding_seconds"] == 1
    assert s.loc["S3", "excluded"]
    assert s.loc["S3", "exclusion_reason"] == "no data found"
    t = by_tube.set_index(["subject_id", "tube_side"])
    assert t.loc[("S1", "L"), "feeding_bouts"] == 2
    assert t.loc[("S1", "L"), "longest_bout_seconds"] == 3
    assert t.loc[("S2", "R"), "tube_contents"] == "sucrose"
    assert len(by_tube) == 6

    out = ca.save_results(tmp_path / "results", frames, seconds, bouts, by_subject, by_tube, {"x": 1})
    saved = pd.read_csv(out / "raw_frames.csv")
    assert saved["frame_start_time_utc"].iloc[0] == "2026-07-29 12:00:00.100"
    assert (out / "run_log.txt").exists()
