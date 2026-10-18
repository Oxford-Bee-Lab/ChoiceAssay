# Choice Assay User Guide (RPi)

This is the top-level setup guide for running ChoiceAssay on Raspberry Pi.

ChoiceAssay uses Expidite for device control and for sync'ing all data to the cloud; see https://github.com/Oxford-Bee-Ops/expidite for more info.

Once the ChoiceAssay code is installed on an RPi, it will run continuously whenever the RPi is powered on.  The code will also update to the latest code in Git each time the device is powered on, but only if you increment the version string in the `pyproject.toml` file.

All recorded videos and activity data are uploaded to an Azure blobstore.

You can use the Expidite web portal to check the status of the devices.

There are Jupyter notebook scripts in `src/etl` that can be used to load, enrich and analyse the data.


## 1) Standard Expidite LED GPIO pins

ChoiceAssay uses Expidite's standard LED manager (`manage_leds="Yes"` in `system.cfg`).

- **Green LED**: GPIO **16** (BCM numbering)
- **Red LED**: GPIO **26** (BCM numbering)

## 2) Wi-Fi configuration

Wi-Fi AP/client configuration is in:

- `src/choice_assay/rpi/my_fleet_config.py`

Specifically in `WIFI_CLIENTS`, e.g.:

- `WifiClient(ssid=..., pw=..., priority=...)`

Add additional WifiClient() entries for any wifi networks you want to use.

This list is loaded by `run_my_sensor.py` through `root_cfg.load_configuration()` and applied by Expidite DeviceManager.  Whenever you restart a device it will get the latest code from Git and add the wifi details to its config.

## 3) Camera configuration

Camera configuration is in:

- `src/choice_assay/rpi/my_fleet_config.py`

Inside `create_choice_assay_device()` under `RpicamSensorCfg(...)`.

The key command to manipulate is:

```text
rpicam-vid --framerate 5 --width 1640 --height 1232 -o FILENAME -t 180000
```

Use online documenation for rpicam-vid if you want to alter camera behaviour.  The `FILENAME` argument must be present and is a special word that is dynamically replaced by Expidite with the actual filename of the video output.

## 4) Flash SD card and install ChoiceAssay code

### A. Flash Raspberry Pi OS

1. Use **Raspberry Pi Imager**.
2. Select a **64-bit** Raspberry Pi OS image (Expidite requires 64-bit).
3. In advanced options, set at least:
   - user/password
   - SSH enabled
   - (optional) preconfigure Wi-Fi for first boot
4. Write the image to SD card, insert card into Pi, and boot.

### B. Prepare Expidite runtime config on the Pi

On the Pi:

1. Create config directory:

   ```bash
   mkdir -p ~/.expidite
   ```

2. Copy your project `system.cfg` to:

   ```bash
   ~/.expidite/system.cfg
   ```

   Start from this repo file:
   - `src/choice_assay/rpi/system.cfg`

3. Create cloud/Git credentials file:

   ```bash
   ~/.expidite/keys.env
   ```

   (`rpi_installer.sh` requires both `system.cfg` and `keys.env`.)

### C. Run installer

Copy the `rpi_installer.sh` file from the Expidite repo (src/expidite_rpi/scripts) to the `.expidite` folder on the Pi.

Run Expidite installer on the Pi:

```bash
cd ~/.expidite && dos2unix rpi_installer.sh && chmod +x rpi_installer.sh && ./rpi_installer.sh
```

What this does:
- Creates/activates the virtual env
- Installs OS deps + Expidite + ChoiceAssay code from your repo
- Configures services/firewall/logging
- Sets startup behavior from `system.cfg`


## 5) Key files in the ChoiceAssay repository

The key ChoiceAssay logic is contained in the following files:

- `src/choice_assay/rpi/system.cfg` tells Expidite which ChoiceAssay files to use:
   - Active start script: `src/choice_assay/rpi/run_my_sensor.py`
   - Active fleet config: `src/choice_assay/rpi/my_fleet_config.py`
- `src/choice_assay/rpi/my_fleet_config.py` defines:
   - Wifi config
   - what processes to run on the ChoiceAssay device
   - per-device config for each RPI
- `src/choice_assay/rpi/choice_assay_trapcam.py` contains the logic for determining when to save a video for ML processing (ie which segments contain activity)
- `src/choice_assay/rpi/choice_assay_pose_processor.py` contained the logic that runs the ML and saves the results to a CSV file, which expidite than syncs to the blobstore.
