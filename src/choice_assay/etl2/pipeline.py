"""ChoiceAssay ETL v2 - the "plumbing" behind ChoiceAssay_Analysis.ipynb.

You should not normally need to edit this file. The feeding definition is in feeding_rules.py and all the
settings are at the top of the notebook.

Steps:
    check_setup()        - are the required packages and the cloud key file available?
    load_devices()       - read devices.csv (friendly names for each device_id)
    load_subjects()      - read and thoroughly check subjects.csv
    download_journals()  - fetch only the CAPOSE journals needed for the subjects from Azure
    load_frames()        - combine those journals and match each frame to a subject
    summarise()          - build the per-subject summary tables
    save_results()       - write everything to a new, time-stamped results folder
"""

from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType

import pandas as pd

JOURNAL_CONTAINER = "expidite-journals"
JOURNAL_PREFIX = "V3_CAPOSE_"
JOURNAL_NAME_RE = re.compile(r"^V3_CAPOSE_([0-9a-f]{12})_(\d{8})\.csv$")
DEVICE_ID_RE = re.compile(r"^[0-9a-f]{12}$")

# The columns we need from each journal (the journals contain many more).
JOURNAL_COLUMNS = [
    "device_id",
    "source_filename",
    "frame_index",
    "frame_start_time",
    "Tube_prob_x",
    "Tube_prob_y",
    "Tube_prob_conf",
    "End_prob_x",
    "End_prob_y",
    "End_prob_conf",
    "L_tube_x",
    "L_tube_y",
    "L_tube_conf",
    "R_tube_x",
    "R_tube_y",
    "R_tube_conf",
]

TEXT_COLUMNS = ["device_id", "source_filename", "frame_start_time"]  # all other journal columns are numbers

REQUIRED_SUBJECT_COLUMNS = ["subject_id", "device", "start_utc", "end_utc", "left_tube", "right_tube"]
OPTIONAL_SUBJECT_COLUMNS = ["exclude"]
# Time formats accepted in subjects.csv. All times are UTC.
TIME_FORMATS = [
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M",  # This is what Excel (UK settings) writes when it re-saves the CSV.
    "%d/%m/%Y %H:%M:%S",
]
YES_VALUES = {"yes", "y", "true", "1", "x"}
NO_VALUES = {"", "no", "n", "false", "0", "nan"}

# Messages shown during the run are also saved to run_log.txt in the results folder.
_run_log: list[str] = []


###############################################################################################################
# Friendly messages and errors
###############################################################################################################
class ChoiceAssayError(Exception):
    """A problem the user can fix. Shown in the notebook without a long Python traceback."""


def say(msg: str) -> None:
    _run_log.append(msg)
    try:
        print(msg)
    except UnicodeEncodeError:  # e.g. an old Windows console that can't show the ✅ symbols
        print(msg.encode("ascii", "replace").decode())


def ok(msg: str) -> None:
    say(f"✅ {msg}")


def warn(msg: str) -> None:
    say(f"⚠️  WARNING: {msg}")


def enable_friendly_errors() -> None:
    """In a notebook, show ChoiceAssayError as a short red message rather than a Python traceback."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ip = get_ipython()
    if ip is None:
        return

    def _handler(
        shell: object,
        etype: type[BaseException],
        evalue: BaseException,
        tb: TracebackType | None,
        tb_offset: int | None = None,
    ) -> None:
        sys.stderr.write(f"\n❌ STOPPED: {evalue}\n\nFix the problem above, then run the notebook again.\n")

    ip.set_custom_exc((ChoiceAssayError,), _handler)


###############################################################################################################
# Step 1: setup
###############################################################################################################
def check_setup(keys_file: Path, download_from_cloud: bool) -> None:
    _run_log.clear()
    say(f"Python {sys.version.split()[0]}, pandas {pd.__version__}")
    if int(pd.__version__.split(".")[0]) < 2:
        msg = f"pandas version 2 or later is required (you have {pd.__version__}). See README.md to install."
        raise ChoiceAssayError(msg)

    if download_from_cloud:
        try:
            import azure.storage.blob  # noqa: F401
        except ImportError:
            msg = "The 'azure-storage-blob' package is not installed. See README.md for the install command."
            raise ChoiceAssayError(msg) from None
        _read_connection_string(keys_file)
        ok(f"Cloud key file found: {keys_file}")
    else:
        ok("DOWNLOAD_FROM_CLOUD is False: only journals already in the local folder will be used.")


def _read_connection_string(keys_file: Path) -> str:
    if not keys_file.exists():
        msg = (
            f"The cloud key file was not found at {keys_file}\n"
            "Ask the project lead for 'keys_choiceassay.env' and put it in that folder "
            "(or set DOWNLOAD_FROM_CLOUD = False to work offline)."
        )
        raise ChoiceAssayError(msg)
    for line in keys_file.read_text(encoding="utf-8-sig").splitlines():
        name, _, value = line.partition("=")
        if name.strip() == "cloud_storage_key" and value.strip():
            return value.strip().strip('"').strip("'")
    msg = f"The key file {keys_file} does not contain a 'cloud_storage_key=...' line."
    raise ChoiceAssayError(msg)


###############################################################################################################
# Step 2: devices.csv and subjects.csv
###############################################################################################################
def _read_csv_for_user(path: Path, what: str) -> pd.DataFrame:
    try:
        # utf-8-sig copes with the invisible "BOM" character Excel adds; dtype=str stops pandas guessing.
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except PermissionError:
        msg = f"Could not open {path}. Is it open in Excel? Close it and try again."
        raise ChoiceAssayError(msg) from None
    except Exception as e:
        msg = f"Could not read {what} file {path}: {e}"
        raise ChoiceAssayError(msg) from None
    df.columns = [str(c).strip() for c in df.columns]
    stripped: pd.DataFrame = df.apply(lambda col: col.str.strip())
    # Drop completely blank rows (Excel sometimes leaves these at the end).
    return stripped[(stripped != "").any(axis=1)].reset_index(drop=True)


def normalise_device_id(value: str) -> str:
    """Accept 'd83add1a11c5', 'D8:3A:DD:1A:11:C5' or 'd8-3a-dd-1a-11-c5'; return 'd83add1a11c5'."""
    return re.sub(r"[:\-\s]", "", str(value)).lower()


def load_devices(path: Path) -> pd.DataFrame:
    """devices.csv maps a friendly device_name (e.g. RPi-3) to the device_id. It is optional."""
    if not path.exists():
        warn(f"No devices file at {path}; the 'device' column in subjects.csv must use device_ids.")
        return pd.DataFrame(columns=["device_id", "device_name"])

    df = _read_csv_for_user(path, "devices")
    missing = [c for c in ("device_id", "device_name") if c not in df.columns]
    if missing:
        msg = f"{path.name} must have columns 'device_id' and 'device_name'. Missing: {missing}"
        raise ChoiceAssayError(msg)

    df["device_id"] = df["device_id"].map(normalise_device_id)
    problems = [
        f"row {excel_row}: '{d}' is not a valid device_id (12 characters, 0-9 and a-f)"
        for excel_row, d in enumerate(df["device_id"], start=2)
        if not DEVICE_ID_RE.match(d)
    ]
    for col in ("device_id", "device_name"):
        dupes = df[col][df[col].str.lower().duplicated()].unique()
        problems += [f"{col} '{d}' appears more than once" for d in dupes]
    if problems:
        raise ChoiceAssayError(f"Problems in {path.name}:\n  - " + "\n  - ".join(problems))

    ok(f"Loaded {len(df)} devices from {path.name}")
    return df[["device_id", "device_name"]]


def _parse_utc(value: str) -> pd.Timestamp | None:
    for fmt in TIME_FORMATS:
        try:
            return pd.Timestamp(datetime.strptime(value, fmt).replace(tzinfo=UTC))
        except ValueError:
            continue
    return None


def load_subjects(path: Path, devices: pd.DataFrame) -> pd.DataFrame:
    """Read subjects.csv and check it thoroughly. All problems are reported together, by row number."""
    if not path.exists():
        msg = (
            f"Subjects file not found: {path}\n"
            "Copy 'subjects_template.csv' to 'subjects.csv' and fill it in (see README.md)."
        )
        raise ChoiceAssayError(msg)

    df = _read_csv_for_user(path, "subjects")
    missing = [c for c in REQUIRED_SUBJECT_COLUMNS if c not in df.columns]
    if missing:
        msg = (
            f"{path.name} is missing these required columns: {missing}\n"
            f"Required columns are: {REQUIRED_SUBJECT_COLUMNS}. Column names must match exactly."
        )
        raise ChoiceAssayError(msg)
    if df.empty:
        msg = f"{path.name} has no subjects in it."
        raise ChoiceAssayError(msg)
    if "exclude" not in df.columns:
        df["exclude"] = ""

    name_to_id = {n.lower(): i for n, i in zip(devices["device_name"], devices["device_id"], strict=True)}
    id_to_name = dict(zip(devices["device_id"], devices["device_name"], strict=True))

    problems: list[str] = []
    device_ids, starts, ends, excludes = [], [], [], []
    # Row numbers start at 2 to match what you see in Excel (row 1 is the header).
    for excel_row, row in enumerate(df.to_dict("records"), start=2):
        r = f"row {excel_row}"
        problems.extend(f"{r}: '{col}' is blank" for col in REQUIRED_SUBJECT_COLUMNS if row[col] == "")
        if row["subject_id"].upper().startswith("EXAMPLE"):
            problems.append(f"{r}: this is an example row from the template - please delete it")

        # Device: either a name from devices.csv or a device_id
        dev = row["device"]
        dev_id = name_to_id.get(dev.lower(), normalise_device_id(dev))
        if dev and not DEVICE_ID_RE.match(dev_id):
            problems.append(f"{r}: device '{dev}' is not in devices.csv and is not a valid device_id")
        device_ids.append(dev_id)

        # Times (UTC)
        start, end = _parse_utc(row["start_utc"]), _parse_utc(row["end_utc"])
        for col, val in (("start_utc", start), ("end_utc", end)):
            if row[col] and val is None:
                problems.append(f"{r}: {col} '{row[col]}' is not a recognised time. Use YYYY-MM-DD HH:MM")
        if start is not None and end is not None and end <= start:
            problems.append(f"{r}: end_utc ({row['end_utc']}) is not after start_utc ({row['start_utc']})")
        starts.append(start)
        ends.append(end)

        exc = row["exclude"].lower()
        if exc not in YES_VALUES | NO_VALUES:
            problems.append(f"{r}: exclude '{row['exclude']}' should be 'yes' or left blank")
        excludes.append(exc in YES_VALUES)

    dupes = df["subject_id"][df["subject_id"].duplicated() & (df["subject_id"] != "")].unique()
    problems += [f"subject_id '{d}' is used more than once - each subject needs a unique id" for d in dupes]

    if problems:
        raise ChoiceAssayError(f"Problems found in {path.name}:\n  - " + "\n  - ".join(problems))

    extra_cols = [c for c in df.columns if c not in REQUIRED_SUBJECT_COLUMNS + OPTIONAL_SUBJECT_COLUMNS]
    subjects = pd.DataFrame(
        {
            "subject_id": df["subject_id"],
            "device_id": device_ids,
            "device_name": [id_to_name.get(d, "") for d in device_ids],
            "start_utc": pd.to_datetime(pd.Series(starts), utc=True),
            "end_utc": pd.to_datetime(pd.Series(ends), utc=True),
            "left_tube": df["left_tube"],
            "right_tube": df["right_tube"],
            "exclude": excludes,
        }
    )
    for col in extra_cols:
        subjects[col] = df[col]

    _check_overlaps(subjects, path.name)

    # Sanity warnings (not errors)
    duration = subjects["end_utc"] - subjects["start_utc"]
    for s in subjects[duration > timedelta(days=3)].to_dict("records"):
        warn(
            f"subject {s['subject_id']} runs for more than 3 days ({s['start_utc']} to {s['end_utc']}). "
            "Is that right?"
        )
    for s in subjects[subjects["start_utc"] > pd.Timestamp.now(tz=UTC)].to_dict("records"):
        warn(f"subject {s['subject_id']} starts in the future ({s['start_utc']}).")

    ok(
        f"Loaded {len(subjects)} subjects on {subjects['device_id'].nunique()} devices from {path.name} "
        f"({subjects['exclude'].sum()} marked exclude). "
        f"Earliest start {subjects['start_utc'].min():%Y-%m-%d %H:%M} UTC, "
        f"latest end {subjects['end_utc'].max():%Y-%m-%d %H:%M} UTC."
    )
    contents = sorted(set(subjects["left_tube"]) | set(subjects["right_tube"]))
    say(f"   Tube contents used (check for typos - each spelling is treated as different): {contents}")
    if extra_cols:
        say(f"   Extra columns that will be copied into the results: {extra_cols}")
    return subjects


def _check_overlaps(subjects: pd.DataFrame, file_name: str) -> None:
    problems = []
    for dev, group in subjects.sort_values("start_utc").groupby("device_id"):
        prev = None
        for s in group.to_dict("records"):
            if prev is not None and s["start_utc"] < prev["end_utc"]:
                problems.append(
                    f"subjects '{prev['subject_id']}' and '{s['subject_id']}' overlap in time on device {dev}"
                )
            prev = s
    if problems:
        msg = (
            f"Problems found in {file_name}:\n  - "
            + "\n  - ".join(problems)
            + "\nOne device can only record one subject at a time."
        )
        raise ChoiceAssayError(msg)


###############################################################################################################
# Step 3: download journals
###############################################################################################################
def _needed_dates(subjects: pd.DataFrame, days_after: int) -> dict[str, set[str]]:
    """The journal dates (YYYYMMDD) we need for each device.

    Journals are named by the day the video was processed, which is usually the day it was recorded but can
    be later if the device fell behind. So we take from the day before each subject starts until
    `days_after` days after it ends.
    """
    needed: dict[str, set[str]] = {}
    for s in subjects.to_dict("records"):
        day = (s["start_utc"] - timedelta(days=1)).normalize()
        last = (s["end_utc"] + timedelta(days=days_after)).normalize()
        while day <= last:
            needed.setdefault(s["device_id"], set()).add(day.strftime("%Y%m%d"))
            day += timedelta(days=1)
    return needed


def _journal_is_needed(name: str, needed: dict[str, set[str]]) -> bool:
    m = JOURNAL_NAME_RE.match(name)
    return m is not None and m.group(2) in needed.get(m.group(1), set())


def download_journals(subjects: pd.DataFrame, keys_file: Path, journals_dir: Path, days_after: int) -> None:
    """Download the journals needed for these subjects. Files already downloaded are not fetched again
    unless they have changed in the cloud (today's journal keeps growing until midnight).
    """
    from azure.storage.blob import ContainerClient

    journals_dir.mkdir(parents=True, exist_ok=True)
    needed = _needed_dates(subjects, days_after)
    try:
        container = ContainerClient.from_connection_string(
            _read_connection_string(keys_file), JOURNAL_CONTAINER
        )
        to_fetch: list[str] = []
        up_to_date = 0
        say(f"Looking for journals in '{JOURNAL_CONTAINER}' for {len(needed)} devices...")
        for device_id in sorted(needed):
            for blob in container.list_blobs(name_starts_with=f"{JOURNAL_PREFIX}{device_id}_"):
                if not _journal_is_needed(blob.name, needed):
                    continue
                local = journals_dir / blob.name
                if local.exists() and local.stat().st_size == blob.size:
                    up_to_date += 1
                else:
                    to_fetch.append(blob.name)
    except Exception as e:
        msg = f"Could not connect to the cloud storage. Check your internet connection and key file.\n({e})"
        raise ChoiceAssayError(msg) from None

    say(f"   {up_to_date} journals already downloaded and up to date; {len(to_fetch)} to download.")

    def _fetch(name: str) -> None:
        tmp = journals_dir / (name + ".partial")
        tmp.write_bytes(container.download_blob(name).readall())
        tmp.replace(journals_dir / name)  # only appears under its real name once complete

    failures = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_fetch, n): n for n in to_fetch}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                future.result()
            except Exception as e:
                failures.append(f"{futures[future]}: {e}")
            if done % 25 == 0 or done == len(to_fetch):
                say(f"   downloaded {done}/{len(to_fetch)}")
    if failures:
        msg = f"{len(failures)} journals failed to download (just run this step again):\n  " + "\n  ".join(
            failures[:10]
        )
        raise ChoiceAssayError(msg)
    ok(f"Journals are in {journals_dir.resolve()}")


###############################################################################################################
# Step 4: combine journals and match frames to subjects
###############################################################################################################
def load_frames(subjects: pd.DataFrame, journals_dir: Path, days_after: int) -> pd.DataFrame:
    needed = _needed_dates(subjects, days_after)
    files = sorted(
        p for p in journals_dir.glob(f"{JOURNAL_PREFIX}*.csv") if _journal_is_needed(p.name, needed)
    )
    if not files:
        msg = (
            f"No journal files for these subjects were found in {journals_dir.resolve()}.\n"
            "Check the dates and devices in subjects.csv, or set DOWNLOAD_FROM_CLOUD = True."
        )
        raise ChoiceAssayError(msg)
    say(f"Reading {len(files)} journal files...")

    parts = []
    for n, path in enumerate(files, start=1):
        try:
            df = pd.read_csv(
                path, usecols=lambda c: c in JOURNAL_COLUMNS, dtype=dict.fromkeys(TEXT_COLUMNS, str)
            )
        except pd.errors.EmptyDataError:
            continue
        except Exception as e:
            warn(f"could not read {path.name} ({e}); skipping it")
            continue
        missing = [c for c in JOURNAL_COLUMNS if c not in df.columns]
        if missing:
            warn(f"{path.name} is missing columns {missing}; skipping it")
            continue
        parts.append(_drop_unreadable_rows(df, path.name))
        if n % 100 == 0:
            say(f"   read {n}/{len(files)}")
    if not parts:
        raise ChoiceAssayError("None of the journal files could be read.")

    frames = pd.concat(parts, ignore_index=True)
    before = len(frames)
    frames = frames.drop_duplicates(subset=["device_id", "source_filename", "frame_index"])
    if before > len(frames):
        say(f"   removed {before - len(frames)} duplicate frames")

    frames["frame_start_time"] = pd.to_datetime(
        frames["frame_start_time"], format="ISO8601", utc=True, errors="coerce"
    )
    bad_times = frames["frame_start_time"].isna().sum()
    if bad_times:
        warn(f"{bad_times} frames had an unreadable frame_start_time and were dropped")
        frames = frames.dropna(subset=["frame_start_time"])

    frames = _match_frames_to_subjects(frames, subjects)
    ok(f"{len(frames):,} frames matched to {frames['subject_id'].nunique()} of {len(subjects)} subjects")
    return frames


def _drop_unreadable_rows(df: pd.DataFrame, file_name: str) -> pd.DataFrame:
    """Make sure every numeric column really is numeric.

    A journal can contain the odd damaged row, e.g. a header line repeated part-way through the file. One such
    row turns a whole column into text, which breaks every calculation. So convert each value to a number and
    drop (and report) any row where a value is present but isn't a number. Blank values are fine.
    """
    bad = pd.Series(data=False, index=df.index)
    for col in JOURNAL_COLUMNS:
        if col in TEXT_COLUMNS:
            continue
        numbers = pd.to_numeric(df[col], errors="coerce")
        bad |= numbers.isna() & df[col].notna()
        df[col] = numbers
    if bad.any():
        warn(f"{file_name}: skipped {bad.sum()} damaged rows (text where a number should be)")
    return df[~bad]


def _match_frames_to_subjects(frames: pd.DataFrame, subjects: pd.DataFrame) -> pd.DataFrame:
    """Give each frame the subject recorded on that device at that time (start <= time < end)."""
    frames = frames.sort_values("frame_start_time")
    subj = subjects.sort_values("start_utc")
    merged = pd.merge_asof(
        frames,
        subj,
        left_on="frame_start_time",
        right_on="start_utc",
        by="device_id",
        direction="backward",
    )
    in_window = merged["subject_id"].notna() & (merged["frame_start_time"] < merged["end_utc"])
    unmatched = merged.loc[~in_window, "device_id"].value_counts()
    if not unmatched.empty:
        say(f"   {unmatched.sum():,} frames were outside every subject's time window and were left out")

    matched = merged[in_window].copy()
    return matched.sort_values(["subject_id", "frame_start_time"]).reset_index(drop=True)


def add_tube_contents(frames: pd.DataFrame) -> pd.DataFrame:
    """After the feeding rules have decided which tube the bee is at, record what was in that tube."""
    frames["tube_contents"] = frames["right_tube"].where(frames["tube_side"] == "R", frames["left_tube"])
    return frames


###############################################################################################################
# Step 5: summaries
###############################################################################################################
def summarise(
    subjects: pd.DataFrame,
    frames: pd.DataFrame,
    seconds: pd.DataFrame,
    bouts: pd.DataFrame,
    max_bad_tube_frames: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (summary_by_subject, summary_by_subject_and_tube). Every subject appears, even with no data."""
    # Per subject
    per_subject = frames.groupby("subject_id").agg(
        videos=("source_filename", "nunique"),
        frames_detected=("frame_index", "size"),
        frames_counted_toward_feeding=("counts_toward_feeding", "sum"),
        frames_bad_tube_location=("bad_tube_location", "sum"),
        first_frame_utc=("frame_start_time", "min"),
        last_frame_utc=("frame_start_time", "max"),
    )

    # Per subject and tube
    feeding_secs = seconds[seconds["feeding"]].groupby(["subject_id", "tube_side"]).size()
    bout_stats = bouts.groupby(["subject_id", "tube_side"]).agg(
        feeding_bouts=("bout_number", "size"),
        longest_bout_seconds=("duration_seconds", "max"),
        first_feeding_utc=("start_utc", "min"),
    )
    frames_by_tube = frames.groupby(["subject_id", "tube_side"])["counts_toward_feeding"].sum()

    rows = []
    for s in subjects.to_dict("records"):
        for side, contents in (("L", s["left_tube"]), ("R", s["right_tube"])):
            key = (s["subject_id"], side)
            rows.append(
                {
                    "subject_id": s["subject_id"],
                    "tube_side": side,
                    "tube_contents": contents,
                    "feeding_seconds": int(feeding_secs.get(key, 0)),
                    "feeding_bouts": int(bout_stats["feeding_bouts"].get(key, 0)),
                    "longest_bout_seconds": bout_stats["longest_bout_seconds"].get(key, 0),
                    "first_feeding_utc": bout_stats["first_feeding_utc"].get(key, pd.NaT),
                    "frames_counted_toward_feeding": int(frames_by_tube.get(key, 0)),
                }
            )
    by_tube = pd.DataFrame(rows)

    by_subject = subjects.set_index("subject_id").join(per_subject).reset_index()
    for col in ("videos", "frames_detected", "frames_counted_toward_feeding", "frames_bad_tube_location"):
        by_subject[col] = by_subject[col].fillna(0).astype(int)
    left = by_tube[by_tube["tube_side"] == "L"].set_index("subject_id")["feeding_seconds"]
    right = by_tube[by_tube["tube_side"] == "R"].set_index("subject_id")["feeding_seconds"]
    by_subject["left_feeding_seconds"] = by_subject["subject_id"].map(left)
    by_subject["right_feeding_seconds"] = by_subject["subject_id"].map(right)
    by_subject["total_feeding_seconds"] = (
        by_subject["left_feeding_seconds"] + by_subject["right_feeding_seconds"]
    )
    total = by_subject["total_feeding_seconds"]
    by_subject["left_preference"] = (by_subject["left_feeding_seconds"] / total.where(total > 0)).round(3)

    # Exclusions: kept in the tables (so you can see them) but flagged.
    reasons = pd.Series("", index=by_subject.index)
    reasons[by_subject["exclude"]] += "marked exclude in subjects.csv; "
    reasons[by_subject["frames_bad_tube_location"] > max_bad_tube_frames] += (
        f"tube near image edge in more than {max_bad_tube_frames} frames; "
    )
    reasons[by_subject["frames_detected"] == 0] += "no data found; "
    by_subject["excluded"] = reasons != ""
    by_subject["exclusion_reason"] = reasons.str.rstrip("; ")

    lead = ["subject_id", "excluded", "exclusion_reason", "device_id", "device_name", "start_utc", "end_utc"]
    lead += ["left_tube", "right_tube", "left_feeding_seconds", "right_feeding_seconds"]
    lead += ["total_feeding_seconds", "left_preference"]
    by_subject = by_subject[lead + [c for c in by_subject.columns if c not in lead]]
    by_subject = by_subject.drop(columns=["exclude"])

    # Copy subject details onto the per-tube table so it can be analysed on its own.
    by_tube = by_tube.merge(
        by_subject.drop(
            columns=[
                "left_tube",
                "right_tube",
                "left_feeding_seconds",
                "right_feeding_seconds",
                "total_feeding_seconds",
                "left_preference",
                "frames_counted_toward_feeding",
            ]
        ),
        on="subject_id",
        how="left",
    )
    lead = ["subject_id", "excluded", "exclusion_reason", "tube_side", "tube_contents", "feeding_seconds"]
    by_tube = by_tube[lead + [c for c in by_tube.columns if c not in lead]]

    for s in by_subject[by_subject["frames_detected"] == 0].to_dict("records"):
        device = s["device_name"] or s["device_id"]
        warn(f"no data found for subject {s['subject_id']} ({device}, {s['start_utc']} to {s['end_utc']})")
    ok(
        f"Summary: {len(by_subject)} subjects, {int(by_subject['excluded'].sum())} excluded, "
        f"{int(by_subject.loc[~by_subject['excluded'], 'total_feeding_seconds'].sum()):,} feeding seconds "
        "in included subjects"
    )
    return by_subject, by_tube


###############################################################################################################
# Step 6: save
###############################################################################################################
RAW_COLUMN_ORDER = [
    "subject_id", "device_id", "device_name", "frame_start_time", "source_filename", "frame_index",
    "tube_side", "tube_contents", "Tube_prob_conf", "in_tube_zone", "counts_toward_feeding",
    "bad_tube_location", "tubes_detected", "prob_to_tube_x_distance", "prob_to_tube_y_distance",
]  # fmt: skip


def _excel_friendly_times(df: pd.DataFrame) -> pd.DataFrame:
    """Write times as 'YYYY-MM-DD HH:MM:SS' (UTC) which Excel and R both read happily."""
    out = df.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.DatetimeTZDtype):
            fmt = "%Y-%m-%d %H:%M:%S.%f" if col == "frame_start_time" else "%Y-%m-%d %H:%M:%S"
            out[col] = out[col].dt.strftime(fmt)
            if col == "frame_start_time":
                out[col] = out[col].str[:-3]  # milliseconds
    return out.rename(columns={"frame_start_time": "frame_start_time_utc"})


def save_results(
    results_root: Path,
    frames: pd.DataFrame,
    seconds: pd.DataFrame,
    bouts: pd.DataFrame,
    by_subject: pd.DataFrame,
    by_tube: pd.DataFrame,
    settings: dict[str, object],
) -> Path:
    """Save to a new folder named by date and time, so earlier results are never overwritten."""
    out = results_root / datetime.now().strftime("%Y-%m-%d_%H%M%S")  # noqa: DTZ005
    out.mkdir(parents=True, exist_ok=False)

    raw = frames[RAW_COLUMN_ORDER + [c for c in frames.columns if c not in RAW_COLUMN_ORDER]]
    tables = {
        "summary_by_subject.csv": by_subject,
        "summary_by_subject_and_tube.csv": by_tube,
        "feeding_bouts.csv": bouts,
        "feeding_seconds.csv": seconds,
        "raw_frames.csv": raw,
    }
    for name, table in tables.items():
        _excel_friendly_times(table).to_csv(out / name, index=False)
        ok(f"Saved {name} ({len(table):,} rows)")

    lines = [f"ChoiceAssay ETL v2 run at {datetime.now(tz=UTC):%Y-%m-%d %H:%M:%S} UTC", "", "SETTINGS"]
    lines += [f"  {k} = {v}" for k, v in settings.items()]
    lines += ["", "LOG", *[f"  {m}" for m in _run_log]]
    (out / "run_log.txt").write_text("\n".join(lines), encoding="utf-8")
    ok(f"All results saved in: {out.resolve()}")
    return out
