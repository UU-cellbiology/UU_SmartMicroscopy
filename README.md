# **Modular Platform for Smart Microscopy**

Welcome to the **UU Smart Microscopy** repository! This Python project automates microscopes for smart (feedback) microscopy experiments. It acquires images, segments cells, computes a control action per cell, and sends a light pattern to a spatial light modulator (DMD) plus an LED power, all in real time. It is used for optogenetic control of cell migration and of the nuclear concentration of the LEXY protein.

---

## **Overview**

This repository provides a **library** for controlling microscopes, **use cases** that run complete experiments with it, and a **launcher** that configures and starts those use cases.

### Key Features
- **Launcher GUI**: pick a use case, edit all parameters with dropdowns, sliders and help texts, save/load configurations, and start the experiment.
- **Experiment GUI** (Tkinter): live camera, segmentation and illumination views, calibration, cell selection and acquisition control.
- **Real-time feedback control**:
  - **AutomaticPath**: steer cell migration along a path (circle, square, triangle, lines), with solid, gradient or wave illumination and collision avoidance.
  - **LEXY_SAM**: control the nuclear concentration of LEXY with a PID, gain-scheduled PID, open-loop, LQR (with Kalman filter), MPC or data-driven MPC (DMPC, an ML model of LEXY) controller, chosen per cell, with per-cell setpoints and normalization.
- **Multi-cell and multi-position** experiments, with Micro-Manager position lists and Fiji ROI sets.
- **z-stacks**, with a configurable focus device and acquisition order.
- **Fiji-friendly output**: after an acquisition, one ImageJ TIFF per position with the segmentation mask as an extra channel.
- **Demo mode**: simulated microscope streaming the example data in `info/demo_data`; no hardware, Micro-Manager or GPU needed.
- **Modular design**: add models, controllers, segmentation methods and microscopes as separate files.

---

## **Repository Structure**

```
UU_SmartMicroscopy/              # repository root
│
├── setup.py, pyproject.toml     # installation (dependencies)
├── LICENSE, CITATION.cff
├── logo.ico                     # icon for a desktop shortcut
│
├── Interface/                   # launcher
│   ├── launcher_gui.py          # configure and start a use case
│   ├── parameter_options.json   # dropdowns, sliders, help texts, required files
│   └── SmartMicroscopy.bat      # Windows shortcut target
│
├── useCases/                    # complete experiments
│   ├── OutcomeDriven/           # full experiment (AutomaticPath or LEXY_SAM)
│   │   ├── OutcomeDriven.py
│   │   └── inputs.yaml          # template of the configuration
│   └── Minimal/                 # quick demo (always the demo microscope and demo model)
│       ├── Minimal.py
│       └── inputs.yaml
│
├── configs/saved_configs/       # configurations written by the launcher (<usecase>_last.yaml)
├── info/                        # demo data and the Micro-Manager demo configuration
│
└── UU_SmartMicroscopy/          # the library (pip-installable package)
    ├── microscopeBridge/        # microscope interfaces
    │   ├── abstract_bridge.py
    │   ├── micromanager.py      # Micro-Manager via pycro-manager (PEX, OPTO, DEMO setups)
    │   └── demo.py              # simulated microscope
    ├── models/                  # smart microscopy models
    │   ├── abstract_model.py
    │   ├── AutomaticPath.py
    │   ├── LEXY_SAM.py
    │   └── demo.py
    ├── segmentation/            # segmentation methods
    │   ├── abstract_detector.py
    │   ├── SAM.py               # Segment Anything (optional dependency)
    │   └── Threshold.py
    ├── Controllers/             # controllers
    │   ├── abstract_controller.py
    │   ├── Circle_pointer.py, Edge_pointer.py   # migration (AutomaticPath)
    │   ├── PID_controller.py, MPC_controller.py, kalman_filter.py   # concentration (LEXY_SAM)
    │   └── LEXY_Model/          # ONNX model of the DMPC controller
    ├── Interface/               # experiment GUI
    │   ├── abstract_interface.py
    │   └── GUI_tkinter.py
    └── configs/                 # shared state and utilities
        ├── globVars.py          # queues, events and calibration shared between threads
        ├── functions.py
        ├── define_lexy_setpoints.py
        ├── positions.py         # Micro-Manager position lists and Fiji ROI sets
        ├── microscopes.json     # microscope profiles: the settings that differ between setups
        ├── microscopes.py       # reads the microscope profiles
        └── scope_devices.py     # focus devices per microscope
```

---

## **Getting Started**

### Prerequisites
- **Python 3.9 or newer** (developed with Python 3.9), including **Tkinter** (part of the python.org and conda installers; on Linux install e.g. `python3-tk`).
- **Micro-Manager** (only for real microscopes or the Micro-Manager demo): install a Micro-Manager 2.0 nightly build that matches your pycro-manager version, and enable *Tools > Options > Run pycro-manager server*.
- **GPU** (only for SAM segmentation): strongly recommended. Without a GPU, use `segmentation: Threshold`.

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/UU-cellbiology/UU_SmartMicroscopy.git
   cd UU_SmartMicroscopy
   ```

2. Create a virtual environment inside the repository folder (the launcher looks for `.venv` there):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # Linux / macOS
   ```

3. Install the library. Use an editable install: the launcher and the use cases run from the cloned folder.
   ```bash
   pip install -e .          # core: demo, Threshold segmentation, AutomaticPath, LEXY_SAM, Micro-Manager
   pip install -e .[sam]     # also Segment Anything segmentation (torch)
   pip install -e .[dmpc]    # also the DMPC controller of LEXY_SAM (onnx and a do-mpc fork, needs git)
   ```
   For SAM on a GPU, install PyTorch with CUDA from [pytorch.org](https://pytorch.org/get-started/locally/) **before** `pip install -e .[sam]`; from PyPI, pip installs the CPU-only build on Windows.

4. SAM model: the first time SAM is used, the checkpoint `sam_vit_h_4b8939.pth` (about 2.4 GB) is downloaded from `https://dl.fbaipublicfiles.com/segment_anything/` into `UU_SmartMicroscopy/UU_SmartMicroscopy/configs/`. On a computer without internet access, place the file there by hand.

---

## **Usage**

### **1. The launcher (recommended)**
```bash
python Interface/launcher_gui.py
```
On Windows you can also double-click `Interface/SmartMicroscopy.bat`. It activates `.venv` (inside the repository, or next to it) and starts the launcher; point a desktop shortcut to it and give the shortcut `logo.ico` as its icon.

In the launcher:
1. Select the use case (top left). It opens on **OutcomeDriven**.
2. Edit the parameters. Every section starts collapsed; hover over a parameter for its help text. Lists such as the per-cell setpoints follow `num_cells`.
3. **Run** saves the configuration as `configs/saved_configs/<usecase>_last.yaml` and starts the use case. The next time, the launcher starts from those values. **Save** / **Load** keep named configurations in `configs/saved_configs/`.

Before starting, the launcher checks that required files exist (e.g. `PositionList.pos` and `RoiSet.zip` for multi-position experiments).

### **2. Running a use case directly**
```bash
python useCases/Minimal/Minimal.py
python useCases/OutcomeDriven/OutcomeDriven.py
```
A use case reads `configs/saved_configs/<usecase>_last.yaml` (written by the launcher) or, if it does not exist, the template `useCases/<usecase>/inputs.yaml`.

- **Minimal**: quick test of the basic functionality. It always uses the simulated microscope and the demo model, with simulated data. No GPU or Micro-Manager needed.
- **OutcomeDriven**: complete experiment with the model, microscope and settings of the configuration.

### **3. Configuration**
The configuration is a YAML file with these sections. The launcher shows a help text for every parameter (from `Interface/parameter_options.json`).

- `general_inputs`: `file_name`, `folder_name` (a relative folder is placed in the repository folder), `model`, `microscope`, number of time points and interval, z-stack (`use_zstack`, `z_device`, `z_mode`, `z_start`, `z_end`, `z_step`), LED power, free-motion time points, channels, `cell_size`.
- `functionalities_PID_LEXY_SAM`: settings of the **LEXY_SAM** model: `num_cells`, `setpoint_name` (`custom` uses `setpoint_array`; other names generate the setpoints), `LEXY_control_parameter`, `LEXY_normalization`, `LEXY_normalization_parameters`, `controller_type` (one per cell: `PID`, `GS`, `OpenLoop`, `LQR`, `MPC`, `DMPC`) with `pid_config`, `lqr_config`, `mpc_config` and `model_parameters`. LQR, MPC and DMPC use a fixed model step of 15 s and do not read `time_interval_s`, so set it to 15 with them.
- `functionalities_AutomaticPath`: settings of the **AutomaticPath** model: `use_positions` (multi-position), `path_type`, `path_pos`, `controller` (`Circle_pointer`, `Edge_pointer`), `illumination_type` (`solid`, `gradient`, `wavegradient`), `edge_width`, `avoidCollision`.
- `advanced_inputs`: display size, acquisition order, pulsed illumination of positions (`inCycles`), calibration coordinates and file, `demo_path`, `segmentation` (`SAM`, `Threshold`).

Microscopes (`microscope`, written as `<bridge>_<profile>`; one profile per setup in `UU_SmartMicroscopy/configs/microscopes.json`):
- `demo`: simulated microscope streaming `info/demo_data/*.tif` (the LEXY data for LEXY_SAM, the migration data otherwise, unless `demo_path` is set).
- `micromanager_DEMO`: Micro-Manager without hardware. Load `info/MMConfig_FeedbackDemo.cfg` in Micro-Manager first; the LED power is only logged.
- `micromanager_PEX`, `micromanager_OPTO`: the setups at Utrecht University.
- Your own microscope: add a profile, see [Adding a microscope](#adding-a-microscope).

Multi-position experiments (AutomaticPath with `use_positions: True`) need two files in `folder_name`: `PositionList.pos` (Micro-Manager stage position list) and `RoiSet.zip` (Fiji ROI set, one ROI per cell, named `<position>_<cell>`, e.g. `pos1_cell1`).

### **4. The experiment GUI**
- **Views**: camera, illumination, segmentation or an RGB overlay (buttons, or the middle mouse button). The cursor position is shown in image pixels.
- **Selections**: right-click the image for the model's menu (e.g. select a cell region, begin the controller). `Show Path` shows the path of AutomaticPath.
- **Calibration**: `Set Calibration Image` projects the calibration spots and `Get Calibration` computes the modulator-to-camera mapping, saved as `cal_file.json` in `folder_name`.
- **Functions**: `Acquire` starts the acquisition; `Abort` stops the experiment. Closing the window ends the experiment.

Start-up takes seconds. The first time SAM is used it takes minutes, because the model is downloaded.

Output in `folder_name`: the Micro-Manager dataset, the segmentation masks, per-cell CSV data, the metadata (`*_metadata.json`, the full configuration plus the git commit) and, after a Micro-Manager acquisition, the Fiji files in `<dataset>_fiji/`.

---

## **Extending the Platform**

Models, microscopes, segmentation methods and controllers are loaded **by name** from the configuration. For example, `model: AutomaticPath` loads the class `AutomaticPath` from `UU_SmartMicroscopy/models/AutomaticPath.py`. To add one:
- **Model**: add `models/<Name>.py` with a class `<Name>` that subclasses `models.abstract_model.AbstractModel` (constructor `(im_height, im_width, functionalities)`), and add the name to `model` in `Interface/parameter_options.json`.
- **Microscope controlled by Micro-Manager**: add a profile, see [Adding a microscope](#adding-a-microscope). No code is needed.
- **Microscope controlled by other software**: add `microscopeBridge/<name>.py` with a class `<name>` that subclasses `microscopeBridge.abstract_bridge.abstract_Bridge`, and a profile with `"bridge": "<name>"`.
- **Segmentation**: add `segmentation/<Name>.py` with a class `<Name>` that subclasses `segmentation.abstract_detector.Abstract_Detector`.

### Adding a microscope
Everything that differs between Micro-Manager setups is in `UU_SmartMicroscopy/configs/microscopes.json`, one entry (profile) per microscope. To add yours:
1. Copy the entry closest to your setup (`PEX` or `OPTO`) and give it a new key, e.g. `MYSCOPE`. The launcher then offers `micromanager_MYSCOPE`.
2. Fill in the names from **your** Micro-Manager configuration (Micro-Manager: *Devices > Device Property Browser* and the configuration groups):

   | Field | Meaning | PEX example |
   |---|---|---|
   | `name` | Name shown when the experiment starts | `"PEXscope"` |
   | `bridge` | Bridge module: `micromanager` (or `demo`) | `"micromanager"` |
   | `mm_config_file` | Micro-Manager configuration to load before running (informative) | `""` |
   | `channel_group` | Configuration group whose presets are the imaging channels | `"Channel"` |
   | `channel_readout` | How to read the current channel: `null` (current preset of `channel_group`) or `{device, property}` | `{"device": "TIFilterBlock1", "property": "Label"}` |
   | `led_power` | `{device, property}` that sets the optogenetic LED power, or `null` | `{"device": "Mightex_BLS(USB)", "property": "normal_CurrentSet"}` |
   | `led_switch` | `{group, on, off}` (configuration presets), `"power"` (write the power, 0 = off, to `led_power`) or `null` | `{"group": "LED", "on": "Blue ON", "off": "Blue OFF"}` |
   | `startup_properties` | `{device, property, value}` entries set once at start | `[]` (OPTO: Mosaic3 `PixelMode` = `256Grays`) |
   | `focus_devices` | Labels of the stepper z drive (`zdrive`) and the piezo / perfect-focus offset (`pfs_offset`); offered for `z_device` | `{"zdrive": "TIZDrive", "pfs_offset": "TIPFSOffset"}` |
   | `transpose_camera` | Camera-to-modulator convention: `false` like PEX, `true` like OPTO. If the illumination is mirrored across the diagonal after calibration, flip it | `false` |
   | `simulated` | `true` for a demo setup: LED changes are printed | `false` |
   | `led_calibration` | LED power to irradiance (mW/cm²) for LEXY_SAM: `{"max_power": ..., "fits": {"<OD>": [polynomial coefficients, highest power first]}}`, or the key of a profile whose calibration to reuse | PEX: `max_power` 1000, fits for OD 0, 0.5, 0.9, 1.4 |

3. Restart the launcher and select `micromanager_MYSCOPE`. A malformed field is reported with a message naming it: the launcher refuses to run while microscopes.json cannot be read, and the Micro-Manager fields are checked before anything is sent to the microscope. Whether `led_calibration` covers the selected attenuation is checked when LEXY_SAM starts.

`led_calibration` is only needed for LEXY_SAM; measure the irradiance at several LED powers for each attenuation filter and fit a polynomial (`numpy.polyfit`). The attenuation values of your fits are added to the launcher's `attenuation` list automatically. A microscope whose hardware cannot be described by these fields needs its own bridge (see above).

### Creating new use cases
1. Make a new folder `useCases/<Name>/` with `<Name>.py` and an `inputs.yaml` template; the launcher lists it automatically.
2. Import the modules you need, e.g.:
   ```python
   from UU_SmartMicroscopy.configs import globVars as gv, functions
   from UU_SmartMicroscopy.microscopeBridge.demo import demo
   from UU_SmartMicroscopy.models.demo import demo as demoModel
   from UU_SmartMicroscopy.Interface.GUI_tkinter import mainWindow
   ```
3. Implement your experiment logic; `useCases/Minimal/Minimal.py` is the simplest example.

---

## **Contributing**

We welcome contributions! Please:
1. Fork the repository
2. Create a feature branch (`git checkout -b feature-name`)
3. Commit changes (`git commit -m "Description"`)
4. Push to the branch (`git push origin feature-name`)
5. Open a Pull Request

---

## **How to cite**

If you use this software, please cite it using the metadata in [CITATION.cff](CITATION.cff) (DOI [10.5281/zenodo.14420262](https://doi.org/10.5281/zenodo.14420262)).

## **License**

MIT, see [LICENSE](LICENSE).

## **Authors & Contact**
- **Alfredo Rates**, **Jakob Schröder**, **Josiah Passmore**, **Menno van Laarhoven**, **Vincent Hellebrekers**, **Ihor Smal**, **Lukas Kapitein**
- Contact: [a.ratessoriano@uu.nl](mailto:a.ratessoriano@uu.nl)

---

**Disclaimer:** this code has been cleaned and optimized using Claude Code.
