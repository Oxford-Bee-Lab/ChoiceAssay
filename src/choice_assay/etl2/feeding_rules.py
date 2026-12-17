"""THE FEEDING DEFINITION - how we decide a bee was feeding, and from which tube.

This file is deliberately short so that it can be reviewed by anyone. The numbers (thresholds) are set
in the notebook, in the "Feeding rules" cell. Only edit this file if you want to change the *logic*.

In plain English, for every video frame in which the camera model detected a bee:

  1. FIND THE TUBES. The model reports the position of the left (L) and right (R) feeding tubes.
     A tube counts as "detected" if its confidence is at least `tube_min_confidence`.

  2. WHICH TUBE IS THE BEE AT? We draw a vertical line half-way between the two tubes (or down the
     middle of the image if both tubes weren't detected). If the proboscis tip ("Tube_prob") is left of
     that line the bee is at the L tube, otherwise the R tube.
     NB: "left" and "right" are as seen IN THE CAMERA IMAGE.

  3. IS THE PROBOSCIS IN THE TUBE ZONE? The proboscis must be within `max_x_distance_from_tube` pixels
     (left/right) and `max_y_distance_from_tube` pixels (up/down) of that tube.

  4. DOES THE FRAME COUNT? A frame counts towards feeding if it is in the tube zone AND the model's
     proboscis confidence is at least `frame_min_confidence`.

  5. FEEDING SECONDS. We group counting frames by subject, tube and clock-second, and add up their
     proboscis confidences. If that sum is MORE than `second_confidence_sum_threshold`, that second is a
     "feeding second". (Using a sum over several frames is more robust than trusting any single frame.)

  6. FEEDING BOUTS. Feeding seconds on the same tube are joined into one "bout" if the gap between them
     is no more than `bout_max_gap_seconds` seconds.

  7. TUBE POSITION CHECK. If a tube is detected within `edge_margin_fraction` of the edge of the image,
     the frame is flagged `bad_tube_location`. A subject with more than `max_bad_tube_frames` such frames
     is marked as excluded in the summary (it is still listed, so you can see why).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

IMAGE_WIDTH = 800  # pixels
IMAGE_HEIGHT = 608  # pixels


@dataclass
class FeedingRules:
    tube_min_confidence: float = 0.5
    frame_min_confidence: float = 0.2
    max_x_distance_from_tube: float = 100
    max_y_distance_from_tube: float = 150
    second_confidence_sum_threshold: float = 1.5
    bout_max_gap_seconds: int = 5
    edge_margin_fraction: float = 0.10
    max_bad_tube_frames: int = 300

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def classify_frames(frames: pd.DataFrame, rules: FeedingRules) -> pd.DataFrame:
    """Steps 1-4 and 7: work out, for every frame, which tube the bee is at and whether it counts."""
    df = frames.copy()

    # Step 1: which tubes were detected?
    left_ok = df["L_tube_conf"] >= rules.tube_min_confidence
    right_ok = df["R_tube_conf"] >= rules.tube_min_confidence
    df["tubes_detected"] = left_ok.astype(int) + right_ok.astype(int)

    # Step 2: which side of the mid-line is the proboscis?
    both_ok = left_ok & right_ok
    df["tube_midpoint_x"] = IMAGE_WIDTH / 2.0
    df.loc[both_ok, "tube_midpoint_x"] = (df["L_tube_x"] + df["R_tube_x"]) / 2.0
    at_left = df["Tube_prob_x"] < df["tube_midpoint_x"]
    df["tube_side"] = at_left.map({True: "L", False: "R"})
    df["tube_x"] = df["R_tube_x"].where(~at_left, df["L_tube_x"])
    df["tube_y"] = df["R_tube_y"].where(~at_left, df["L_tube_y"])

    # Step 3: is the proboscis close enough to that tube?
    df["prob_to_tube_x_distance"] = df["Tube_prob_x"] - df["tube_x"]
    df["prob_to_tube_y_distance"] = df["Tube_prob_y"] - df["tube_y"]
    df["in_tube_zone"] = (df["prob_to_tube_x_distance"].abs() < rules.max_x_distance_from_tube) & (
        df["prob_to_tube_y_distance"].abs() < rules.max_y_distance_from_tube
    )

    # Step 4: does this frame count towards feeding?
    df["counts_toward_feeding"] = df["in_tube_zone"] & (df["Tube_prob_conf"] >= rules.frame_min_confidence)

    # Step 7: is either tube suspiciously close to the edge of the image?
    min_x = IMAGE_WIDTH * rules.edge_margin_fraction
    max_x = IMAGE_WIDTH - min_x
    min_y = IMAGE_HEIGHT * rules.edge_margin_fraction
    max_y = IMAGE_HEIGHT - min_y
    bad = pd.Series(data=False, index=df.index)
    for side in ("L", "R"):
        x, y = df[f"{side}_tube_x"], df[f"{side}_tube_y"]
        bad |= (x < min_x) | (x > max_x) | (y < min_y) | (y > max_y)
    df["bad_tube_location"] = bad

    return df


def feeding_seconds(frames: pd.DataFrame, rules: FeedingRules) -> pd.DataFrame:
    """Step 5: one row per subject / tube / second that had counting frames."""
    counting = frames[frames["counts_toward_feeding"]].copy()
    counting["second_utc"] = counting["frame_start_time"].dt.floor("s")
    seconds = (
        counting.groupby(["subject_id", "tube_side", "second_utc"])
        .agg(
            tube_contents=("tube_contents", "first"),
            frames_in_second=("Tube_prob_conf", "size"),
            confidence_sum=("Tube_prob_conf", "sum"),
            confidence_max=("Tube_prob_conf", "max"),
        )
        .reset_index()
    )
    seconds["feeding"] = seconds["confidence_sum"] > rules.second_confidence_sum_threshold
    return seconds


def feeding_bouts(seconds: pd.DataFrame, rules: FeedingRules) -> pd.DataFrame:
    """Step 6: join feeding seconds that are close together into bouts."""
    feeding = seconds[seconds["feeding"]].sort_values(["subject_id", "tube_side", "second_utc"]).copy()
    gap = feeding.groupby(["subject_id", "tube_side"])["second_utc"].diff().dt.total_seconds()
    # A new bout starts at the first feeding second, or after a gap longer than allowed.
    # (A gap of N missing seconds means consecutive feeding seconds are N + 1 seconds apart.)
    new_bout = gap.isna() | (gap > rules.bout_max_gap_seconds + 1)
    feeding["bout_number"] = new_bout.groupby([feeding["subject_id"], feeding["tube_side"]]).cumsum()
    bouts = (
        feeding.groupby(["subject_id", "tube_side", "bout_number"])
        .agg(
            tube_contents=("tube_contents", "first"),
            start_utc=("second_utc", "min"),
            end_utc=("second_utc", "max"),
            feeding_seconds=("second_utc", "size"),
        )
        .reset_index()
    )
    bouts["duration_seconds"] = (bouts["end_utc"] - bouts["start_utc"]).dt.total_seconds() + 1
    return bouts
