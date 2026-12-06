"""
launcher_GUI.py
Launcher GUI for UU_smart_microscopy

Features:
- Top bar: Select use case (left) + Save / Load / Run buttons (right, same y-level)
- Collapsible sections per YAML top-level group (all start collapsed)
- Opens on the OutcomeDriven use case
- Collapsible PID config
- Sliders + numeric entry (with integer enforcement for specified fields)
- Lists editable vertically, add button stays below
- Linked lists:
    * LEXY_SAM (section functionalities_PID_LEXY_SAM):
        - setpoint_array
        - LEXY_normalization_parameters
        - LEXY_control_parameter
        - LEXY_normalization
        - controller_type
      controlled by num_cells
    * AutomaticPath:
        - power_array
        - path_type
        - path_pos
        - illumination_type
- Dependent dropdowns (e.g. z_device options follow the selected microscope)
- Dropdowns and slider limits from parameter_options.json
- Microscope list and focus devices from the microscope profiles (UU_SmartMicroscopy/configs/microscopes.json)
- Save / Load config (YAML) and last_used auto-save
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import yaml
from pathlib import Path
import subprocess
import json
import copy
import os
import sys

# ============================================================
# PATH SETUP
# ============================================================

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]

PACKAGE_ROOT = PROJECT_ROOT / "UU_SmartMicroscopy"
USECASE_DIR = PROJECT_ROOT / "useCases"
CONFIGS_DIR = PROJECT_ROOT / "configs"
SAVED_DIR = CONFIGS_DIR / "saved_configs"

PARAM_JSON = CURRENT_FILE.parent / "parameter_options.json"

SAVED_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD PARAMETER OPTIONS
# ============================================================

default_options = {
    "dropdowns": {},
    "default_values": {},
    "slider_limits": {},
    "int_fields": [],
    "help": {},
    "requires_files": {}
}

if PARAM_JSON.exists():
    try:
        with open(PARAM_JSON, "r") as f:
            param_opts = json.load(f)

        # Merge missing keys with defaults
        for k, v in default_options.items():
            if k not in param_opts:
                param_opts[k] = v

    except Exception as e:
        print("Failed to load parameter_options.json:", e)
        param_opts = default_options

else:
    param_opts = default_options


# ============================================================
# MICROSCOPE PROFILES
# ============================================================

MICROSCOPES_MODULE = PACKAGE_ROOT / "configs" / "microscopes.py"

# why the profiles could not be read (shown before a run), or "" when they loaded
MICROSCOPE_PROFILE_ERROR = ""

# logical focus devices, in the order the z_device options list them
FOCUS_DEVICE_ORDER = ("zdrive", "pfs_offset")


def load_microscope_profiles():
    """
    Read the microscope profiles (UU_SmartMicroscopy/configs/microscopes.json).

    The helper module is loaded from its file rather than imported, so the launcher does not
    need the dependencies of the package (it only uses the standard library).

    Return
    ----------
    :return: (tuple) helper module, {profile key: profile}; (None, {}) if they cannot be read
    """

    import importlib.util

    global MICROSCOPE_PROFILE_ERROR

    try:
        spec = importlib.util.spec_from_file_location("uu_microscopes", MICROSCOPES_MODULE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.load_profiles()

    except Exception as e:
        MICROSCOPE_PROFILE_ERROR = str(e)
        print("Failed to load the microscope profiles:", e)
        return None, {}


def apply_microscope_profiles(opts):
    """
    Offer the microscopes of microscopes.json in the launcher: the microscope dropdown lists
    one '<bridge>_<key>' entry per profile, and the z_device options follow the focus_devices
    of the selected profile (stepper z drive first, piezo / PFS offset second).

    Parameters
    ----------
    :param opts: (dictionary) parameter options, changed in place
    """

    module, profiles = load_microscope_profiles()

    if not profiles:
        return

    labels = [module.label(k, p) for k, p in profiles.items()]

    opts.setdefault("dropdowns", {})["microscope"] = labels

    # focus devices per microscope, ordered by KEY (stepper z drive, then piezo / PFS offset,
    # then any other), whatever order the profile writes them in. by_key lets the dropdown
    # convert a value by the kind of device rather than by its position in the list.
    by_key = {}
    options = {}
    for k, p in profiles.items():
        fd = {str(name): str(dev) for name, dev in (p.get("focus_devices") or {}).items()}
        ordered = [fd[name] for name in FOCUS_DEVICE_ORDER if fd.get(name)]
        ordered += [dev for name, dev in fd.items() if name not in FOCUS_DEVICE_ORDER]
        by_key[module.label(k, p)] = fd
        options[module.label(k, p)] = ordered

    z_spec = opts.setdefault("dependent_dropdowns", {}).setdefault("z_device", {})
    z_spec["depends_on"] = "microscope"
    z_spec["options"] = options
    z_spec["by_key"] = by_key

    # attenuation filters: add the ODs that any profile has an LED calibration for, so a new
    # microscope's filters can be chosen without editing parameter_options.json
    try:
        attenuation = list(opts.setdefault("dropdowns", {}).get("attenuation", []))
        known_ods = [float(v) for v in attenuation]
        for k in profiles:
            cal = module.led_calibration(k, profiles)
            for od in ((cal or {}).get("fits") or {}) if isinstance(cal, dict) else []:
                if not any(abs(float(od) - v) < 1e-9 for v in known_ods):
                    attenuation.append(float(od))
                    known_ods.append(float(od))
        opts["dropdowns"]["attenuation"] = sorted(attenuation, key=float)
    except (TypeError, ValueError) as e:
        print("Could not add the attenuation values of the microscope profiles:", e)

    # the tooltip names every profile, so a new microscope is explained where it is chosen
    names = "; ".join(
        "{0} = {1}".format(module.label(k, p), p.get("name", k))
        for k, p in profiles.items()
    )
    help_texts = opts.setdefault("help", {})
    help_texts["microscope"] = (help_texts.get("microscope", "") + " Profiles: " + names + ".").strip()


apply_microscope_profiles(param_opts)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def read_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def write_yaml(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f)


def find_usecases():
    if not USECASE_DIR.exists():
        return []

    return [
        p.name
        for p in USECASE_DIR.iterdir()
        if p.is_dir()
    ]


def find_usecase_script(folder):
    """
    Prefer:
        folder/folder.py

    Otherwise use the first .py file that is not __init__.py.
    """

    candidate = folder / f"{folder.name}.py"

    if candidate.exists():
        return candidate

    for p in folder.glob("*.py"):
        if not p.name.startswith("__"):
            return p

    return None


def missing_required_files(model_name, folder_name, config=None):
    """
    Check the extra files a model needs but the launcher does not create.

    Some experiments are driven by files prepared by hand beforehand: a Micro-Manager position
    list and a Fiji ROI set. They used to be opened without any guard, so a missing file
    surfaced as a bare traceback after the launcher had already closed.

    An entry of requires_files is either a plain list of files, or a mapping
    {"when": {...}, "files": [...]} whose files are only needed when the configuration matches
    every condition - AutomaticPath, for instance, needs them only with use_positions on.

    Parameters
    ----------
    :param model_name: (string) selected model
    :param folder_name: (string) experiment folder configured by the user
    :param config: (dictionary or None) the configuration, flattened, for the conditions

    Return
    ----------
    :return: (list of tuples) (filename, explanation) for every required file that is missing
    """

    required = param_opts.get("requires_files", {}).get(model_name, [])

    if isinstance(required, dict):

        values = config or {}

        for key, expected in required.get("when", {}).items():
            if values.get(key) != expected:
                return []

        required = required.get("files", [])

    if not required:
        return []

    missing = []

    for entry in required:
        #entries are [filename, explanation]
        fname = entry[0] if isinstance(entry, (list, tuple)) else str(entry)
        hint = entry[1] if isinstance(entry, (list, tuple)) and len(entry) > 1 else ""

        #a relative folder is resolved against the repository folder, like the use cases do
        folder = Path(folder_name) if folder_name else None
        if folder is not None and not folder.is_absolute():
            folder = PROJECT_ROOT / folder

        if folder is None or not (folder / fname).is_file():
            missing.append((fname, hint))

    return missing


def _coerce_numeric_strings(val):
    """
    Turn number-looking strings into numbers, recursively inside lists.

    YAML reads a literal like 1e-7 (no decimal point) as the STRING '1e-7'.
    """

    if isinstance(val, str):

        try:
            num = float(val)
        except ValueError:
            return val

        text = val.strip().lower()

        if num.is_integer() and "." not in text and "e" not in text:
            return int(num)

        return num

    if isinstance(val, (list, tuple)):
        return [_coerce_numeric_strings(v) for v in val]

    return val


def parse_field_text(text):
    """
    Turn the text of an entry back into a value: number, list, mapping, bool or string.
    """

    s = str(text).strip()

    try:
        val = eval(s, {"__builtins__": {}})
    except Exception:
        val = s

    return _coerce_numeric_strings(val)


def merge_configs(template, last):
    """
    Overlay a saved configuration on the use-case template.

    Every section and key of the template is kept, so parameters that exist only in the
    template still show up. Values from the saved configuration win. Nested groups are
    merged key by key; a nested group stored as text is parsed back into a mapping, and
    left at the template value if it cannot be parsed.
    """

    merged = copy.deepcopy(template)

    # parameters retired in parameter_options.json must not come back from old files
    obsolete = set(param_opts.get("obsolete_parameters", []))

    # parameters that moved to another section (e.g. the confocal settings) are placed where
    # the template now keeps them, instead of appearing twice
    moved = param_opts.get("moved_parameters", {})

    for params in merged.values():
        if isinstance(params, dict):
            for key in obsolete:
                params.pop(key, None)

    for section, params in (last or {}).items():

        if not isinstance(params, dict):
            merged[section] = params
            continue

        target = merged.setdefault(section, {})

        for key, val in params.items():

            if key in obsolete:
                continue

            # destinations may be nested, e.g. "advanced_inputs.confocal"
            if key in moved and moved[key] != section:
                group = merged
                for part in moved[key].split("."):
                    group = group.setdefault(part, {})
                group[key] = val
                continue

            template_val = target.get(key)

            if isinstance(template_val, dict):

                if isinstance(val, str):
                    parsed = parse_field_text(val)
                    val = parsed if isinstance(parsed, dict) else None

                if isinstance(val, dict):
                    group = copy.deepcopy(template_val)
                    group.update(val)
                    target[key] = group

                continue

            target[key] = val

    # a section whose parameters all moved away (e.g. an old top-level "confocal") is dropped
    for section in [s for s, p in merged.items() if p == {} and s not in template]:
        del merged[section]

    return merged



# ============================================================
# TOOLTIP
# ============================================================

class Tooltip:
    """
    Small hover tooltip, used by the info markers next to parameters whose meaning or
    interactions are not obvious from the name alone.
    """

    def __init__(self, widget, text, wraplength=420):

        self.widget = widget
        self.text = text
        self.wraplength = wraplength
        self.window = None

        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _event=None):

        if self.window or not self.text:
            return

        #place the tooltip just below the marker
        x = self.widget.winfo_rootx() + 16
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4

        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)
        self.window.wm_geometry(f"+{x}+{y}")

        tk.Label(
            self.window,
            text=self.text,
            justify="left",
            background="#ffffe0",
            relief="solid",
            borderwidth=1,
            wraplength=self.wraplength,
            padx=6,
            pady=4
        ).pack()

    def hide(self, _event=None):

        if self.window:
            self.window.destroy()
            self.window = None


def add_info_marker(parent, key):
    """
    Add a hoverable info marker for a parameter, if help text exists for it.

    Parameters
    ----------
    :param parent: (tk widget) container to place the marker in
    :param key: (string) parameter name

    Return
    ----------
    :return: (tk widget or None) the marker, or None when there is no help text
    """

    text = param_opts.get("help", {}).get(key)

    if not text:
        return None

    marker = ttk.Label(parent, text="ⓘ", foreground="#0a58ca", cursor="question_arrow")
    Tooltip(marker, text)

    return marker


# ============================================================
# COLLAPSIBLE FRAME
# ============================================================

class CollapsibleFrame(ttk.Frame):

    def __init__(self, parent, text="", *args, collapsed=False, **kwargs):

        super().__init__(parent, *args, **kwargs)

        self.parent = parent

        self.columnconfigure(0, weight=1)

        # ----------------------------------------------------
        # Content frame
        # ----------------------------------------------------

        self._frame = ttk.Frame(self)

        self._frame.grid(
            row=1,
            column=0,
            sticky="nsew"
        )

        self._visible = True

        # ----------------------------------------------------
        # Header
        # ----------------------------------------------------

        self.header = ttk.Frame(self)

        self.header.grid(
            row=0,
            column=0,
            sticky="ew"
        )

        self.header.columnconfigure(
            1,
            weight=1
        )

        self.toggle_btn = ttk.Button(
            self.header,
            width=2,
            text="▼",
            command=self.toggle
        )

        self.toggle_btn.grid(
            row=0,
            column=0,
            padx=(2, 4)
        )

        self.title = ttk.Label(
            self.header,
            text=text,
            font=("Segoe UI", 10, "bold")
        )

        self.title.grid(
            row=0,
            column=1,
            sticky="w"
        )

        # start folded when requested: the launcher opens with every section collapsed
        if collapsed:
            self.toggle()

    def toggle(self):

        if self._visible:

            self._frame.grid_remove()

            self.toggle_btn.configure(
                text="▲"
            )

            self._visible = False

        else:

            self._frame.grid()

            self.toggle_btn.configure(
                text="▼"
            )

            self._visible = True

    def inner(self):
        return self._frame


# ============================================================
# LIST EDITOR
# ============================================================

class ListEditor(ttk.Frame):

    def __init__(
        self,
        parent,
        values,
        single_row=False,
        linked_group=None,
        register_cb=None,
        dropdown_options=None
    ):

        super().__init__(parent)

        self.parent = parent

        self.entries = []

        self.single_row = single_row

        self.linked_group = linked_group

        self.register_cb = register_cb
        self.dropdown_options = dropdown_options

        # ----------------------------------------------------
        # Rows container
        # ----------------------------------------------------

        self.rows_frame = ttk.Frame(self)

        self.rows_frame.pack(
            side="top",
            fill="x",
            expand=True
        )

        # ----------------------------------------------------
        # Initial values
        # ----------------------------------------------------

        for v in values:
            self.add_row(v)

        # ----------------------------------------------------
        # Add button
        # ----------------------------------------------------

        if not single_row:

            self.add_btn = ttk.Button(
                self,
                text="+ Add",
                width=6,
                command=self.add_blank_row
            )

            self.add_btn.pack(
                side="top",
                anchor="w",
                pady=(4, 0)
            )

        # ----------------------------------------------------
        # Register linked editor
        # ----------------------------------------------------

        if (
            self.register_cb is not None
            and self.linked_group is not None
        ):

            self.register_cb(
                self.linked_group,
                self
            )

    # --------------------------------------------------------
    # Add row
    # --------------------------------------------------------

    def add_row(self, value=""):

        var = tk.StringVar(
            value=str(value)
        )

        row = ttk.Frame(
            self.rows_frame
        )

        if self.dropdown_options is not None:

            entry = ttk.Combobox(
                row,
                values=self.dropdown_options,
                textvariable=var,
                width=40,
                state="readonly"
            )

        else:

            entry = ttk.Entry(
                row,
                textvariable=var,
                width=50
            )

        entry.pack(
            side="left",
            fill="x",
            expand=True,
            padx=(2, 2),
            pady=2
        )

        # ----------------------------------------------------
        # Remove button
        # ----------------------------------------------------

        if not self.single_row:

            remove = ttk.Button(
                row,
                text="−",
                width=2,
                command=lambda r=row: self.remove_row(r)
            )

            remove.pack(
                side="left",
                padx=(4, 0)
            )

        row.pack(
            fill="x",
            expand=True
        )

        self.entries.append(
            (row, var)
        )

    # --------------------------------------------------------
    # Add blank row
    # --------------------------------------------------------

    def add_blank_row(self):

        # ----------------------------------------------------
        # Linked list
        # ----------------------------------------------------

        if (
            self.linked_group
            and self.register_cb
        ):

            self.register_cb(
                self.linked_group,
                ("add", self)
            )

            return

        # ----------------------------------------------------
        # Normal list
        # ----------------------------------------------------

        self.add_row("")

    # --------------------------------------------------------
    # Remove row
    # --------------------------------------------------------

    def remove_row(self, row):

        for i, (r, v) in enumerate(self.entries):

            if r is row:

                # ------------------------------------------------
                # Linked list
                # ------------------------------------------------

                if (
                    self.linked_group
                    and self.register_cb
                ):

                    self.register_cb(
                        self.linked_group,
                        ("remove", i, self)
                    )

                    return

                # ------------------------------------------------
                # Normal list
                # ------------------------------------------------

                r.destroy()

                self.entries.pop(i)

                return

    # --------------------------------------------------------
    # Append blank row
    # --------------------------------------------------------

    def append_blank(self):

        # A dropdown row must not start blank: empty rows are dropped when saving, so the
        # list would silently come out shorter than num_cells. Start from the previous row's
        # choice, or the first option.
        if self.dropdown_options is not None:

            if self.entries:
                self.add_row(self.entries[-1][1].get())
            elif self.dropdown_options:
                self.add_row(self.dropdown_options[0])
            else:
                self.add_row("")

            return

        self.add_row("")

    # --------------------------------------------------------
    # Remove row by index
    # --------------------------------------------------------

    def remove_row_at_index(self, index):

        if 0 <= index < len(self.entries):

            row, var = self.entries[index]

            row.destroy()

            self.entries.pop(index)

    # --------------------------------------------------------
    # Get list
    # --------------------------------------------------------

    def get_list(self):

        out = []

        for r, v in self.entries:

            s = v.get().strip()

            if s == "":
                continue

            # ------------------------------------------------
            # Try to interpret nested Python/YAML-like values
            # ------------------------------------------------

            try:
                val = eval(
                    s,
                    {
                        "__builtins__": {}
                    }
                )

            except Exception:
                val = s

            out.append(val)

        return out


# ============================================================
# CONFIG EDITOR
# ============================================================

class ConfigEditor(ttk.Frame):

    def __init__(
        self,
        master,
        usecase_name,
        yaml_config,
        config_path,
        apply_last=True
    ):

        super().__init__(master)

        self.master = master

        self.usecase_name = usecase_name

        self.yaml_config = yaml_config or {}

        self.config_path = config_path

        # ----------------------------------------------------
        # Widget storage
        # ----------------------------------------------------

        self.entries = {}

        # dropdowns whose options follow another parameter: (key, spec, combobox, variable)
        self.dependent_dropdowns = []

        # ----------------------------------------------------
        # Linked list groups
        # ----------------------------------------------------

        self.link_groups = {}

        # ====================================================
        # DEFINE LIST DEPENDENCIES
        # ====================================================

        # AutomaticPath:
        #
        # Every row represents one path/cell.
        #
        self.linked_list_groups = {

            "AutomaticPath_arrays": {
                "power_array",
                "path_type",
                "path_pos",
                "illumination_type",
            },

            # LEXY_SAM (section functionalities_PID_LEXY_SAM):
            #
            # Number of rows is controlled by num_cells.
            #
            "PID_LEXY_SAM_arrays": {
                "setpoint_array",
                "LEXY_normalization_parameters",
                "LEXY_control_parameter",
                "LEXY_normalization",
                "controller_type",
            },
        }

        # ----------------------------------------------------
        # Top label
        # ----------------------------------------------------

        ttk.Label(
            self,
            text=f"Configuration: {usecase_name}",
            font=("Segoe UI", 12, "bold")
        ).pack(
            anchor="w",
            pady=(6, 4),
            padx=6
        )

        # ====================================================
        # SCROLLABLE AREA
        # ====================================================

        canvas = tk.Canvas(
            self,
            borderwidth=0
        )

        scrollbar = ttk.Scrollbar(
            self,
            orient="vertical",
            command=canvas.yview
        )

        self.content_frame = ttk.Frame(
            canvas
        )

        self.content_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(
                scrollregion=canvas.bbox("all")
            )
        )

        canvas.create_window(
            (0, 0),
            window=self.content_frame,
            anchor="nw"
        )

        canvas.configure(
            yscrollcommand=scrollbar.set
        )

        canvas.bind_all(
            "<MouseWheel>",
            lambda event: canvas.yview_scroll(
                int(-1 * (event.delta / 120)),
                "units"
            )
        )

        canvas.pack(
            side="left",
            fill="both",
            expand=True
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )

        # ====================================================
        # LOAD LAST USED CONFIG
        # ====================================================

        # Start from the use-case template (inputs.yaml), so parameters added there - for
        # example by a merge - always appear, then overlay the values of the last run. Nested
        # groups are merged key by key for the same reason, and a group that was saved as text
        # by an older launcher (e.g. "{'zdrive': 'ZDrive'}") is parsed back into a mapping.

        self.yaml_config = copy.deepcopy(
            self.yaml_config
        )

        last_path = (
            SAVED_DIR
            / f"{usecase_name}_last.yaml"
        )

        # Skipped when a specific configuration was loaded with 'Load': overlaying the last
        # run on top of it would silently replace the loaded values.
        if apply_last and last_path.exists():

            try:

                self.yaml_config = merge_configs(
                    self.yaml_config,
                    read_yaml(last_path) or {}
                )

            except Exception as e:

                print("Could not merge the last used configuration:", e)

        # ====================================================
        # BUILD GUI
        # ====================================================

        for section, params in self.yaml_config.items():

            cf = CollapsibleFrame(
                self.content_frame,
                text=section,
                collapsed=True
            )

            cf.pack(
                fill="x",
                padx=6,
                pady=6,
                anchor="n"
            )

            inner = cf.inner()

            for key, val in (
                params or {}
            ).items():

                self._make_row(
                    inner,
                    section,
                    key,
                    val
                )

        # ====================================================
        # INITIAL SYNCHRONIZATION
        # ====================================================

        # First synchronize AutomaticPath lists.
        self._synchronize_linked_lists()

        # Then synchronize PID lists with num_cells.
        self._synchronize_num_cells()

        # Dependent dropdowns: fill their options from the parameter they depend on, and
        # follow it when it changes.
        self._wire_dependent_dropdowns()

        # ====================================================
        # BOTTOM CONTROLS
        # ====================================================

        bottom = ttk.Frame(self)

        bottom.pack(
            fill="x",
            pady=8
        )

        ttk.Button(
            bottom,
            text="Save current as...",
            command=self.save_as
        ).pack(
            side="left",
            padx=8
        )

        ttk.Button(
            bottom,
            text="Save (overwrite last)",
            command=self.save_last
        ).pack(
            side="left",
            padx=8
        )

    # ========================================================
    # LINKED LIST CALLBACK
    # ========================================================

    def _list_register_cb(
        self,
        group,
        editor_or_event
    ):

        if group not in self.link_groups:

            self.link_groups[group] = []

        # ====================================================
        # ADD ROW
        # ====================================================

        if (
            isinstance(editor_or_event, tuple)
            and editor_or_event[0] == "add"
        ):

            for editor in list(
                self.link_groups[group]
            ):

                editor.append_blank()

            return

        # ====================================================
        # REMOVE ROW
        # ====================================================

        if (
            isinstance(editor_or_event, tuple)
            and editor_or_event[0] == "remove"
        ):

            _, index, source_editor = (
                editor_or_event
            )

            for editor in list(
                self.link_groups[group]
            ):

                editor.remove_row_at_index(
                    index
                )

            return

        # ====================================================
        # REGISTER EDITOR
        # ====================================================

        self.link_groups[group].append(
            editor_or_event
        )

    # ========================================================
    # DETERMINE LINKED GROUP
    # ========================================================

    def _get_linked_group(
        self,
        section,
        key
    ):

        if (
            section == "functionalities_AutomaticPath"
            and key in self.linked_list_groups[
                "AutomaticPath_arrays"
            ]
        ):

            return "AutomaticPath_arrays"

        if (
            section == "functionalities_PID_LEXY_SAM"
            and key in self.linked_list_groups[
                "PID_LEXY_SAM_arrays"
            ]
        ):

            return "PID_LEXY_SAM_arrays"

        return None

    # ========================================================
    # SYNCHRONIZE LINKED LISTS
    # ========================================================

    def _synchronize_linked_lists(self):

        """
        For linked list groups where there is no master
        numeric parameter, make all lists have the same length.

        The longest existing list determines the initial length.
        """

        for group, editors in (
            self.link_groups.items()
        ):

            # PID_LEXY_SAM is controlled by num_cells,
            # so it is handled separately.
            if group == "PID_LEXY_SAM_arrays":
                continue

            if not editors:
                continue

            target_length = max(
                len(editor.entries)
                for editor in editors
            )

            for editor in editors:

                while (
                    len(editor.entries)
                    < target_length
                ):

                    editor.append_blank()

                while (
                    len(editor.entries)
                    > target_length
                ):

                    editor.remove_row_at_index(
                        len(editor.entries) - 1
                    )

    # ========================================================
    # SYNCHRONIZE PID LISTS WITH num_cells
    # ========================================================

    def _synchronize_num_cells(self):

        """
        Make the PID_LEXY_SAM lists have exactly num_cells
        rows.
        """

        num_cells_key = (
            "functionalities_PID_LEXY_SAM.num_cells"
        )

        if num_cells_key not in self.entries:
            return

        widget = self.entries[
            num_cells_key
        ]

        if not (
            isinstance(widget, tuple)
            and isinstance(widget[0], tk.Variable)
        ):
            return

        var, is_int = widget

        try:

            num_cells = int(
                round(var.get())
            )

        except Exception:

            return

        if num_cells < 1:
            return

        editors = self.link_groups.get(
            "PID_LEXY_SAM_arrays",
            []
        )

        for editor in editors:

            # Add rows
            while (
                len(editor.entries)
                < num_cells
            ):

                editor.append_blank()

            # Remove rows
            while (
                len(editor.entries)
                > num_cells
            ):

                editor.remove_row_at_index(
                    len(editor.entries) - 1
                )

    # ========================================================
    # num_cells CALLBACK
    # ========================================================

    def _num_cells_changed(
        self,
        *_args
    ):

        self._synchronize_num_cells()

    # ========================================================
    # MAKE ROW
    # ========================================================

    # ========================================================
    # DEPENDENT DROPDOWNS
    # ========================================================

    def _wire_dependent_dropdowns(self):

        """
        Link dropdowns whose options depend on another parameter, as declared under
        "dependent_dropdowns" in parameter_options.json. Example: the focus devices differ
        per microscope, so the z_device list follows the selected microscope (its options are
        filled from configs/microscopes.json by apply_microscope_profiles).

        A value that is not valid for the new selection takes the option at the same position
        (stepper z drive first, piezo / PFS offset second), or the first option otherwise.
        Legacy logical z devices ('zdrive', 'pfs_offset') map to the first/second option.
        """

        legacy_index = {
            "zdrive": 0,
            "pfs_offset": 1
        }

        for key, spec, cb, var in self.dependent_dropdowns:

            master_key = spec.get("depends_on", "")
            options_by_value = spec.get("options", {})

            master_var = None

            for fullkey, widget in self.entries.items():

                if (
                    fullkey.split(".", 1)[1] == master_key
                    and isinstance(widget, tk.StringVar)
                ):

                    master_var = widget
                    break

            if master_var is None:
                continue

            def refresh(
                *_args,
                cb=cb,
                var=var,
                master_var=master_var,
                options_by_value=options_by_value,
                by_key=spec.get("by_key", {})
            ):

                # no option table at all (e.g. the microscope profiles could not be read):
                # keep the value instead of clearing it and saving it cleared
                if not options_by_value:
                    return

                options = list(
                    options_by_value.get(master_var.get(), [])
                )

                # where the current choice sat in the list it came from, so that switching
                # microscope keeps the same kind of device: a piezo / PFS offset must not
                # silently become the stepper z drive
                previous = list(cb.cget("values") or [])

                cb.configure(values=options)

                current = var.get()

                if current in options:
                    return

                # z_device: convert by the KIND of device (zdrive / pfs_offset), read from the
                # profiles, so the stepper drive never silently becomes the piezo or back
                new_devices = by_key.get(master_var.get())

                if new_devices is not None:

                    kind = current if current in legacy_index else next(
                        (name for devices in by_key.values()
                         for name, dev in devices.items() if dev == current),
                        None
                    )

                    if kind is not None:
                        # '' when this microscope has no such device: the run then warns
                        # instead of driving the stack with the other device
                        var.set(new_devices.get(kind, ""))
                        return

                if current in previous:
                    idx = previous.index(current)
                else:
                    idx = legacy_index.get(current)

                if idx is not None and idx < len(options):
                    var.set(options[idx])
                else:
                    var.set(options[0] if options else "")

            refresh()

            master_var.trace_add(
                "write",
                refresh
            )

    def _make_nested_group(
        self,
        parent,
        section,
        key,
        value
    ):
        """
        Draw a nested yaml mapping as a collapsible group with one typed field per entry.

        Only pid_config used to be drawn this way. Every other mapping (lqr_config, mpc_config,
        model_parameters, z_device_names) fell through to a single text box and was saved back
        as a STRING, which breaks the model: LEXY_SAM writes into mpc_config and reads the other
        groups by key.
        """

        cf = CollapsibleFrame(
            parent,
            text=key,
            collapsed=True
        )

        cf.pack(
            fill="x",
            padx=6,
            pady=2
        )

        help_text = param_opts.get("help", {}).get(key)

        if help_text:

            ttk.Label(
                cf.inner(),
                text=help_text,
                foreground="#555555",
                wraplength=640,
                justify="left"
            ).pack(
                anchor="w",
                padx=8,
                pady=(2, 4)
            )

        fields = {}

        for k, v in value.items():

            row = ttk.Frame(
                cf.inner()
            )

            row.pack(
                fill="x",
                pady=2,
                padx=6
            )

            ttk.Label(
                row,
                text=k,
                width=28,
                anchor="w"
            ).pack(
                side="left",
                padx=(0, 6)
            )

            info = add_info_marker(row, k)

            if info is not None:
                info.pack(
                    side="left",
                    padx=(0, 6)
                )

            # PID coefficients keep their three labelled boxes
            if (
                k == "PID_coef"
                and isinstance(v, list)
                and len(v) == 3
            ):

                coef_vars = {}

                for i, name in enumerate(("P", "I", "D")):

                    ttk.Label(
                        row,
                        text=f"{name}:"
                    ).pack(
                        side="left",
                        padx=(4, 2)
                    )

                    var = tk.DoubleVar(
                        value=float(v[i])
                    )

                    ttk.Entry(
                        row,
                        textvariable=var,
                        width=8
                    ).pack(
                        side="left",
                        padx=(0, 6)
                    )

                    coef_vars[name] = var

                fields[k] = ("pid_coef", coef_vars)

            elif isinstance(v, bool):

                var = tk.BooleanVar(
                    value=v
                )

                ttk.Checkbutton(
                    row,
                    variable=var
                ).pack(
                    side="left"
                )

                fields[k] = ("bool", var)

            elif isinstance(v, (int, float)):

                var = tk.StringVar(
                    value=repr(v)
                )

                ttk.Entry(
                    row,
                    textvariable=var,
                    width=14
                ).pack(
                    side="left"
                )

                fields[k] = ("number", var)

            elif isinstance(v, (list, tuple)):

                var = tk.StringVar(
                    value=str(list(v))
                )

                ttk.Entry(
                    row,
                    textvariable=var,
                    width=48
                ).pack(
                    side="left",
                    fill="x",
                    expand=True
                )

                fields[k] = ("list", var)

            else:

                var = tk.StringVar(
                    value="" if v is None else str(v)
                )

                ttk.Entry(
                    row,
                    textvariable=var,
                    width=40
                ).pack(
                    side="left",
                    fill="x",
                    expand=True
                )

                fields[k] = ("text", var)

        self.entries[
            f"{section}.{key}"
        ] = {"__nested__": fields}

    def _read_nested_group(
        self,
        fields
    ):
        """
        Rebuild a nested group from its fields with proper Python types, so the yaml gets
        numbers and lists, not their text.
        """

        group = {}

        for sub_key, (kind, var) in fields.items():

            if kind == "pid_coef":

                group[sub_key] = [
                    float(var[name].get())
                    for name in ("P", "I", "D")
                ]

            elif kind == "bool":

                group[sub_key] = bool(var.get())

            elif kind == "number":

                group[sub_key] = parse_field_text(var.get())

            elif kind == "list":

                val = parse_field_text(var.get())

                group[sub_key] = (
                    list(val)
                    if isinstance(val, (list, tuple))
                    else [val]
                )

            else:

                group[sub_key] = var.get()

        return group


    def _make_row(
        self,
        parent,
        section,
        key,
        value
    ):

        # ====================================================
        # OBSOLETE PARAMETERS (listed in parameter_options.json) are not shown or saved
        # ====================================================

        if key in param_opts.get("obsolete_parameters", []):

            return

        # ====================================================
        # NESTED GROUPS (pid_config, lqr_config, mpc_config, model_parameters, z_device_names, ...)
        # ====================================================

        if isinstance(value, dict):

            self._make_nested_group(
                parent,
                section,
                key,
                value
            )

            return

        # ====================================================
        # NORMAL ROW
        # ====================================================

        row = ttk.Frame(parent)

        row.pack(
            fill="x",
            pady=2,
            padx=6
        )

        # ====================================================
        # LABEL
        # ====================================================

        lbl = ttk.Label(
            row,
            text=key,
            width=28,
            anchor="w"
        )

        lbl.pack(
            side="left",
            padx=(0, 6)
        )

        # hoverable explanation for parameters whose meaning or interactions are not
        # obvious from the name (which controller supports which illumination, which
        # options are multi-position only, what shape path_pos expects, ...)
        info = add_info_marker(row, key)

        if info is not None:
            info.pack(
                side="left",
                padx=(0, 6)
            )

        # ====================================================
        # OPTIONS
        # ====================================================

        dropdowns = param_opts.get(
            "dropdowns",
            {}
        )

        slider_limits = param_opts.get(
            "slider_limits",
            {}
        )

        int_fields = set(
            param_opts.get(
                "int_fields",
                []
            )
        )

        # Fixed-size lists
        fixed_lists = {
            "cell_size",
            "nucleus_size",
            "LEXY_normalization_parameters",
            "cali_coordinates"
        }

        # Per-cell parameters in PID_LEXY_SAM linked lists: convert scalar to list for backwards compatibility
        if (
            section == "functionalities_PID_LEXY_SAM"
            and key in self.linked_list_groups.get("PID_LEXY_SAM_arrays", set())
            and not isinstance(value, list)
        ):
            value = [value] if value is not None else ["PID"]

        # ====================================================
        # DEPENDENT DROPDOWN (options follow another parameter, e.g. z_device on microscope)
        # ====================================================

        dependent = param_opts.get(
            "dependent_dropdowns",
            {}
        ).get(key)

        if dependent and not isinstance(value, list):

            var = tk.StringVar(
                value="" if value is None else str(value)
            )

            cb = ttk.Combobox(
                row,
                values=[],
                textvariable=var,
                width=40,
                state="readonly"
            )

            cb.pack(
                side="left",
                fill="x",
                expand=True
            )

            self.entries[
                f"{section}.{key}"
            ] = var

            self.dependent_dropdowns.append(
                (key, dependent, cb, var)
            )

            return

        # ====================================================
        # DROPDOWN
        # ====================================================

        if key in dropdowns and not isinstance(value, list):

            opt = dropdowns[key]

            var = tk.StringVar(
                value=(
                    value
                    if value is not None
                    else (
                        opt[0]
                        if opt
                        else ""
                    )
                )
            )

            cb = ttk.Combobox(
                row,
                values=opt,
                textvariable=var,
                width=40,
                state="readonly"
            )

            cb.pack(
                side="left",
                fill="x",
                expand=True
            )

            self.entries[
                f"{section}.{key}"
            ] = var

            return

        # ====================================================
        # LIST
        # ====================================================

        if isinstance(value, list):

            single_row = (
                key in fixed_lists
            )

            linked_group = (
                self._get_linked_group(
                    section,
                    key
                )
            )

            editor = ListEditor(
                row,
                value,
                single_row=single_row,
                linked_group=linked_group,
                register_cb=self._list_register_cb,
                dropdown_options=(
                    dropdowns[key]
                    if key in dropdowns
                    else None
                )
            )

            editor.pack(
                side="left",
                fill="x",
                expand=True
            )

            self.entries[
                f"{section}.{key}"
            ] = editor

            return

        # ====================================================
        # BOOLEAN
        # ====================================================

        if isinstance(value, bool):

            var = tk.BooleanVar(
                value=value
            )

            cb = ttk.Checkbutton(
                row,
                variable=var
            )

            cb.pack(
                side="left"
            )

            self.entries[
                f"{section}.{key}"
            ] = var

            return

        # ====================================================
        # NUMERIC
        # ====================================================

        if isinstance(value, (int, float)):

            is_int = (
                key in int_fields
                or key == "num_cells"
            )

            limits = slider_limits.get(
                key
            )

            var = tk.DoubleVar(
                value=float(value)
            )

            # ------------------------------------------------
            # Slider
            # ------------------------------------------------

            if limits:

                low, high, step = limits

                scale = tk.Scale(
                    row,
                    variable=var,
                    from_=low,
                    to=high,
                    orient="horizontal",
                    resolution=step,
                    showvalue=False,
                    length=300
                )

                scale.pack(
                    side="left",
                    fill="x",
                    expand=True
                )

            # ------------------------------------------------
            # Entry
            # ------------------------------------------------

            ent_var = tk.StringVar(
                value=(
                    str(int(value))
                    if is_int
                    else str(value)
                )
            )

            ent = ttk.Entry(
                row,
                textvariable=ent_var,
                width=8
            )

            ent.pack(
                side="left",
                padx=(6, 0)
            )

            # ------------------------------------------------
            # Slider -> Entry
            # ------------------------------------------------

            def sync_scale(*_):

                v = var.get()

                if is_int:

                    ent_var.set(
                        str(
                            int(round(v))
                        )
                    )

                else:

                    ent_var.set(
                        str(
                            round(v, 4)
                        )
                    )

            var.trace_add(
                "write",
                sync_scale
            )

            # ------------------------------------------------
            # Entry -> Slider
            # ------------------------------------------------

            def sync_entry(*_):

                s = ent_var.get()

                try:

                    if is_int:
                        v = int(s)
                    else:
                        v = float(s)

                    var.set(v)

                except Exception:
                    pass

            ent_var.trace_add(
                "write",
                sync_entry
            )

            self.entries[
                f"{section}.{key}"
            ] = (
                var,
                is_int
            )

            # =================================================
            # SPECIAL: num_cells
            # =================================================

            if (
                section
                == "functionalities_PID_LEXY_SAM"
                and key == "num_cells"
            ):

                var.trace_add(
                    "write",
                    self._num_cells_changed
                )

            return

        # ====================================================
        # FALLBACK STRING
        # ====================================================

        var = tk.StringVar(
            value=str(value)
        )

        ttk.Entry(
            row,
            textvariable=var,
            width=50
        ).pack(
            side="left",
            fill="x",
            expand=True
        )

        self.entries[
            f"{section}.{key}"
        ] = var

    # ========================================================
    # SAVE AS
    # ========================================================

    def save_as(self):

        conf = self.get_config()

        p = filedialog.asksaveasfilename(
            defaultextension=".yaml",
            initialdir=str(SAVED_DIR)
        )

        if not p:
            return

        try:

            write_yaml(
                p,
                conf
            )

            messagebox.showinfo(
                "Saved",
                f"Saved configuration to {p}"
            )

        except Exception as e:

            messagebox.showerror(
                "Save failed",
                str(e)
            )

    # ========================================================
    # SAVE LAST
    # ========================================================

    def save_last(self):

        conf = self.get_config()

        last_path = (
            SAVED_DIR
            / f"{self.usecase_name}_last.yaml"
        )

        try:

            write_yaml(
                last_path,
                conf
            )

            messagebox.showinfo(
                "Saved",
                f"Saved last config to {last_path}"
            )

        except Exception as e:

            messagebox.showerror(
                "Save failed",
                str(e)
            )

    # ========================================================
    # GET CONFIG
    # ========================================================

    def get_config(self):

        out = {}

        for fullkey, widget in (
            self.entries.items()
        ):

            section, key = (
                fullkey.split(".", 1)
            )

            out.setdefault(
                section,
                {}
            )

            # =================================================
            # NESTED GROUPS (pid_config, lqr_config, mpc_config, model_parameters, z_device_names, ...)
            # =================================================

            if (
                isinstance(widget, dict)
                and "__nested__" in widget
            ):

                out[
                    section
                ][key] = self._read_nested_group(
                    widget["__nested__"]
                )

                continue

            # =================================================
            # NORMAL NUMERIC PARAMETERS
            # =================================================

            if (
                isinstance(widget, tuple)
                and isinstance(
                    widget[0],
                    tk.Variable
                )
            ):

                var, is_int = widget

                val = var.get()

                if is_int:

                    val = int(
                        round(val)
                    )

                else:

                    try:

                        if float(val).is_integer():

                            val = int(
                                float(val)
                            )

                        else:

                            val = float(val)

                    except Exception:
                        pass

                out[
                    section
                ][key] = val

            # =================================================
            # NORMAL TK VARIABLES
            # =================================================

            elif (
                isinstance(widget, tk.StringVar)
                or isinstance(widget, tk.BooleanVar)
                or isinstance(widget, tk.DoubleVar)
            ):

                out[
                    section
                ][key] = widget.get()

            # =================================================
            # LIST EDITOR
            # =================================================

            elif isinstance(
                widget,
                ListEditor
            ):

                out[
                    section
                ][key] = widget.get_list()

            # =================================================
            # FALLBACK
            # =================================================

            else:

                try:

                    out[
                        section
                    ][key] = widget.get()

                except Exception:

                    out[
                        section
                    ][key] = widget

        return out


# ============================================================
# MAIN LAUNCHER APP
# ============================================================

class LauncherApp(ttk.Frame):

    def __init__(self, root):

        super().__init__(root)

        self.root = root

        root.title(
            "UU Smart Microscopy — Launcher"
        )

        root.geometry(
            "1100x780"
        )

        self.pack(
            fill="both",
            expand=True
        )

        self.usecase_var = tk.StringVar()

        # ====================================================
        # TOP BAR
        # ====================================================

        top = ttk.Frame(self)

        top.pack(
            fill="x",
            padx=8,
            pady=8
        )

        # ----------------------------------------------------
        # LEFT SIDE
        # ----------------------------------------------------

        left = ttk.Frame(top)

        left.pack(
            side="left",
            anchor="w",
            fill="x",
            expand=True
        )

        ttk.Label(
            left,
            text="Select Use Case:",
            font=("Segoe UI", 11)
        ).pack(
            side="left",
            padx=(0, 8)
        )

        self.combo = ttk.Combobox(
            left,
            textvariable=self.usecase_var,
            values=find_usecases(),
            state="readonly",
            width=40
        )

        self.combo.pack(
            side="left"
        )

        ttk.Button(
            left,
            text="Load",
            command=self.load_usecase
        ).pack(
            side="left",
            padx=(8, 0)
        )

        # ----------------------------------------------------
        # RIGHT SIDE
        # ----------------------------------------------------

        right = ttk.Frame(top)

        right.pack(
            side="right",
            anchor="e"
        )

        ttk.Button(
            right,
            text="💾 Save Config",
            command=self.save_config
        ).pack(
            side="right",
            padx=6
        )

        ttk.Button(
            right,
            text="📂 Load Config",
            command=self.load_config
        ).pack(
            side="right",
            padx=6
        )

        ttk.Button(
            right,
            text="▶ Run",
            command=self.run_usecase
        ).pack(
            side="right",
            padx=6
        )

        # ====================================================
        # EDITOR CONTAINER
        # ====================================================

        self.editor_container = ttk.Frame(self)

        self.editor_container.pack(
            fill="both",
            expand=True,
            padx=6,
            pady=(0, 6)
        )

        self.config_editor = None

        self.current_usecase_folder = None

        self.current_yaml_path = None

        # open on the main use case, so its configuration is ready without an extra click
        default_usecase = next(
            (u for u in find_usecases() if u.lower() == "outcomedriven"),
            None
        )

        if default_usecase:

            self.usecase_var.set(default_usecase)

            self.after_idle(self.load_usecase)

    # ========================================================
    # SAVE CONFIG
    # ========================================================

    def save_config(self):

        if not self.config_editor:

            messagebox.showwarning(
                "No config",
                "Load a use case first."
            )

            return

        self.config_editor.save_as()

    # ========================================================
    # LOAD CONFIG
    # ========================================================

    def load_config(self):

        if not self.config_editor:

            messagebox.showwarning(
                "No config",
                "Load a use case first."
            )

            return

        p = filedialog.askopenfilename(
            initialdir=str(SAVED_DIR),
            filetypes=[
                (
                    "YAML files",
                    "*.yml *.yaml"
                ),
                (
                    "All",
                    "*.*"
                )
            ]
        )

        if not p:
            return

        try:

            conf = read_yaml(p)

            # -----------------------------------------------
            # Reload original YAML
            # -----------------------------------------------

            original = read_yaml(
                self.current_yaml_path
            )

            # Overlay the loaded file on the use-case template key by key, nested groups
            # included, so parameters the preset predates still appear and groups it stored
            # as text are repaired. The last-used configuration is NOT re-applied on top:
            # before, _last.yaml was always layered over the result, silently replacing the
            # values of the preset that was just loaded.
            merged = merge_configs(
                original,
                conf or {}
            )

            self._build_editor(
                merged,
                apply_last=False
            )

            messagebox.showinfo(
                "Loaded",
                f"Loaded configuration from {p}"
            )

        except Exception as e:

            messagebox.showerror(
                "Load failed",
                str(e)
            )

    # ========================================================
    # LOAD USE CASE
    # ========================================================

    def load_usecase(self):

        name = self.usecase_var.get()

        if not name:

            messagebox.showwarning(
                "Select use case",
                "Please select a use case first."
            )

            return

        usecase_folder = (
            USECASE_DIR
            / name
        )

        yaml_path = (
            usecase_folder
            / "inputs.yaml"
        )

        if not yaml_path.exists():

            messagebox.showerror(
                "Missing inputs.yaml",
                f"No inputs.yaml found for {name}"
            )

            return

        try:

            base_conf = (
                read_yaml(
                    yaml_path
                )
                or {}
            )

            # -----------------------------------------------
            # Apply default values
            # -----------------------------------------------

            for sect, params in (
                base_conf.items()
            ):

                for k, v in params.items():

                    if (
                        v is None
                        or (
                            isinstance(v, str)
                            and v.strip() == ""
                        )
                    ):

                        if (
                            k
                            in param_opts.get(
                                "default_values",
                                {}
                            )
                        ):

                            base_conf[
                                sect
                            ][k] = param_opts[
                                "default_values"
                            ][k]

            self.current_usecase_folder = (
                usecase_folder
            )

            self.current_yaml_path = (
                yaml_path
            )

            self._build_editor(
                base_conf
            )

        except Exception as e:

            messagebox.showerror(
                "Error",
                str(e)
            )

    # ========================================================
    # BUILD EDITOR
    # ========================================================

    def _build_editor(
        self,
        config_dict,
        apply_last=True
    ):

        # Destroy previous editor
        for ch in (
            self.editor_container.winfo_children()
        ):

            ch.destroy()

        self.config_editor = ConfigEditor(
            self.editor_container,
            self.usecase_var.get(),
            config_dict,
            self.current_yaml_path,
            apply_last=apply_last
        )

        self.config_editor.pack(
            fill="both",
            expand=True
        )

    # ========================================================
    # RUN USE CASE
    # ========================================================

    def preflight_checks(self, conf):
        """
        Validate the configuration before launching the use case.

        Parameters
        ----------
        :param conf: (dictionary) merged configuration about to be written and run

        Return
        ----------
        :return: (bool) True if the experiment may start
        """

        #flatten the yaml sections so parameters can be looked up by name
        flat = {}
        for section, body in conf.items():
            if isinstance(body, dict):
                flat.update(body)

        model = str(flat.get("model", ""))
        folder = flat.get("folder_name", "")

        # ----------------------------------------------------
        # Microscope profile (Minimal always runs the demo microscope)
        # ----------------------------------------------------

        known = param_opts.get("dropdowns", {}).get("microscope", [])
        microscope = str(flat.get("microscope", ""))

        if MICROSCOPE_PROFILE_ERROR and self.usecase_var.get() != "Minimal":

            messagebox.showerror(
                "Microscope profiles not readable",
                "UU_SmartMicroscopy/configs/microscopes.json could not be read:\n\n"
                "{0}\n\nFix the file and restart the launcher.".format(MICROSCOPE_PROFILE_ERROR)
            )

            return False

        if known and microscope not in known and self.usecase_var.get() != "Minimal":

            messagebox.showerror(
                "Unknown microscope",
                "There is no microscope profile '{0}'.\n\n"
                "Choose one of: {1}\n\n"
                "or add a profile for it to UU_SmartMicroscopy/configs/microscopes.json.".format(
                    microscope, ", ".join(known))
            )

            return False

        # ----------------------------------------------------
        # Extra files that the launcher does not create
        # ----------------------------------------------------

        missing = missing_required_files(model, folder, flat)

        if missing:

            detail = "\n\n".join(
                "- {0}\n  {1}".format(name, hint)
                for name, hint in missing
            )

            messagebox.showerror(
                "Missing files for {0}".format(model),
                "{0} needs files that are prepared before the experiment and are not "
                "created by this launcher.\n\nMissing from\n{1}\n\n{2}".format(
                    model,
                    folder if folder else "(no folder set)",
                    detail
                )
            )

            return False

        # ----------------------------------------------------
        # Path definitions for migration experiments
        # ----------------------------------------------------

        if model == "AutomaticPath":

            for i, entry in enumerate(flat.get("path_pos", []) or []):

                if not isinstance(entry, (list, tuple)) or len(entry) < 2:

                    messagebox.showerror(
                        "Invalid path_pos",
                        "path_pos entry {0} is {1}.\n\n"
                        "Each entry needs at least a centre and a radius, for example:\n"
                        "    [[500, 500], 100]           (circle or square)\n"
                        "    [[500, 500], [100, 200], 60] (rectangle, 60 points)\n\n"
                        "The radius may be a single value or an [rx, ry] pair; the number "
                        "of points is optional.".format(i, entry)
                    )

                    return False

        # ----------------------------------------------------
        # Z-stack device
        # ----------------------------------------------------

        if flat.get("use_zstack", False) and not flat.get("z_device", ""):

            messagebox.showwarning(
                "No z device selected",
                "A z-stack is enabled but no z_device is set.\n\n"
                "The stack will be driven by whichever focus device Micro-Manager currently "
                "has selected, which may not be the one you intend."
            )

        return True

    def run_usecase(self):

        if not self.config_editor:

            messagebox.showwarning(
                "No use case",
                "Please load a use case first."
            )

            return

        # ----------------------------------------------------
        # Save last used configuration
        # ----------------------------------------------------

        conf = (
            self.config_editor.get_config()
        )

        # ----------------------------------------------------
        # Pre-flight checks
        #
        # Catch configuration problems here, while the launcher is still open and the user
        # can fix them, instead of letting the use case crash on the microscope.
        # ----------------------------------------------------

        if not self.preflight_checks(conf):
            return

        last_path = (
            SAVED_DIR
            / f"{self.usecase_var.get()}_last.yaml"
        )

        write_yaml(
            last_path,
            conf
        )

        # ----------------------------------------------------
        # Find script
        # ----------------------------------------------------

        folder = (
            USECASE_DIR
            / self.usecase_var.get()
        )

        script = find_usecase_script(
            folder
        )

        if not script:

            messagebox.showerror(
                "No script",
                f"No runnable script found in {folder}"
            )

            return

        # ----------------------------------------------------
        # Launch with the project's virtual environment if there is one (inside the repository,
        # or next to it), otherwise with the interpreter that runs this launcher. The use case
        # runs from the repository folder, so relative paths in the configuration resolve there.
        # ----------------------------------------------------

        python_executable = Path(sys.executable)

        for venv in (PROJECT_ROOT / ".venv", PROJECT_ROOT.parent / ".venv"):

            candidate = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

            if candidate.exists():
                python_executable = candidate
                break

        # gui entry points run under pythonw.exe: use python.exe so the console output is visible
        if python_executable.name.lower() == "pythonw.exe":
            python_executable = python_executable.with_name("python.exe")

        try:

            subprocess.Popen(
                [
                    str(python_executable),
                    str(script)
                ],
                cwd=str(PROJECT_ROOT)
            )

        except Exception as e:

            messagebox.showerror(
                "Could not start the use case",
                f"{python_executable} {script}\n\n{e}"
            )

            return

        self.tk.quit()

        # messagebox.showinfo(
        #     "Running",
        #     f"Started {script.name}"
        # )


# ============================================================
# ENTRY POINT
# ============================================================

def main():

    root = tk.Tk()

    app = LauncherApp(
        root
    )

    root.mainloop()


if __name__ == "__main__":
    main()
