# ChoiceAssay analysis (ETL v2)

Turn the data recorded by the ChoiceAssay devices into feeding results tables, using one notebook:
**`ChoiceAssay_Analysis.ipynb`**.

## What's in this folder

| File | What it is | Do you edit it? |
|---|---|---|
| `ChoiceAssay_Analysis.ipynb` | The notebook you run | No (except the feeding rules, if you mean to) |
| `Visualise.ipynb` | Plots to check the results (run it after the analysis) | No |
| `subjects_template.csv` | A blank subjects file to copy | No, copy it to `subjects.csv` |
| `subjects.csv` | **Your** list of subjects | **Yes** |
| `devices.csv` | Friendly names (`RPi-1`...) for each device's ID | Only when a device is added or replaced |
| `feeding_rules.py` | How "feeding" is defined, in plain English and code | Only to change the definition |
| `pipeline.py` | Downloading, checking and combining the data | No |
| `plots.py` | The plots used by `Visualise.ipynb` | No |
| `data/journals/` | Downloaded data (created automatically) | No |
| `results/` | One dated folder per run (created automatically) | No |

## One-time setup

1. Install Python 3.11 or later, and an editor that runs notebooks, such as
   [VS Code](https://code.visualstudio.com/) with its Python and Jupyter extensions.
2. Install the packages this notebook needs. Open a terminal and run:

   ```
   pip install pandas azure-storage-blob jupyter matplotlib
   ```

3. Get the cloud key file `keys_choiceassay.env` from the project lead and put it in a folder called
   `.expidite` in your home folder (on Windows: `C:\Users\<your name>\.expidite\keys_choiceassay.env`).

## Filling in subjects.csv

Copy `subjects_template.csv` to `subjects.csv` in this folder, delete the two `EXAMPLE` rows, and add
**one row per subject** (one bee in one device for one trial).

| Column | Required? | What to put | Example |
|---|---|---|---|
| `subject_id` | Yes | A unique name for this subject | `R33-RPi14` |
| `device` | Yes | The device name from `devices.csv`, or the device ID | `RPi-14` or `d83addbca1c9` |
| `start_utc` | Yes | When recording for this subject started, **in UTC** | `2026-07-30 13:30` |
| `end_utc` | Yes | When recording for this subject ended, **in UTC** | `2026-07-31 13:30` |
| `left_tube` | Yes | What was in the tube on the **left of the camera image** | `sucrose` |
| `right_tube` | Yes | What was in the tube on the **right of the camera image** | `0.1mM caffeine` |
| `exclude` | No | `yes` to exclude this subject from the results (e.g. a tube leaked) | `yes` |
| anything else | No | Add any columns you like (colony, round, treatment, weights, notes...). They are copied into the results. | |

### ⚠️ Times are UTC

All times in `subjects.csv`, and in the results, are **UTC (GMT)**, not UK local time.
During British Summer Time (last Sunday in March to last Sunday in October), UTC is **one hour behind**
UK clocks. If you started at 14:30 on the lab clock in July, enter `13:30`. In winter, UK time and UTC
are the same.

### Tips

- Write times as `YYYY-MM-DD HH:MM`, e.g. `2026-07-30 13:30`. If Excel changes them to
  `30/07/2026 13:30` when you save, that's fine too.
- **Left and right are as seen in the camera image.** Check a video if you aren't sure which way round
  the device sees the tubes.
- Subjects on the same device must not overlap in time. Back-to-back is fine.
- Save as **CSV** (in Excel: *File > Save As > CSV UTF-8*), not `.xlsx`.
- You don't have to get it right first time. The notebook checks the file and lists every problem with
  its row number.

## Running the analysis

Open `ChoiceAssay_Analysis.ipynb` and choose **Run All**. The first run downloads the data, which can take
a few minutes. Later runs reuse it. The results are saved in a new folder such as `results/2026-12-03_141500/`.
The notebook's last section explains each output file.

`raw_frames.csv` can be very large (about 130 MB for 40 subjects) and may have more rows than Excel can
open. Use the summary files for everyday analysis. Open the raw file in R or Python if you need it.

## Checking the results with plots

After the analysis, open `Visualise.ipynb` and choose **Run All**. It uses the latest results folder by default.
To use an older run, change `RESULTS_RUN` at the top. It shows:

1. **Tube positions**: where each device saw its left and right tubes. Each device should form a tight cluster
   inside the dashed box.
2. **Proboscis position relative to the tube**: confident detections should be packed around the tube, inside
   the dashed tube zone from the feeding rules.
3. **Heatmaps by device and date**: frames counted toward feeding, and feeding seconds. These make a
   device that behaves differently from the others easy to spot.

The notebook explains what to look for under each plot. The plots are also saved as PNGs in a `plots` folder
inside the results folder.

## Changing the feeding definition

The thresholds are in the **Feeding rules** cell of the notebook. `feeding_rules.py` explains each step in
plain English at the top, and the code below it follows the same numbered steps. Every run saves the rules
it used in `run_log.txt`, next to the results.
