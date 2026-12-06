#region Prelude
#region Description
''' DESCRIPTION
Microscope profiles: the settings that differ between setups, read from microscopes.json.

Each profile is one entry of microscopes.json, keyed by its profile name (e.g. 'PEX'). The
launcher offers every profile as '<bridge>_<key>' (e.g. 'micromanager_PEX'), or as just
'<bridge>' when the key equals the bridge ('demo'). The use case resolves that choice with
resolve(), and passes the profile on to the bridge (Micro-Manager group and device names,
start-up properties, focus devices), to the calibration in globVars (camera orientation) and
to LEXY_SAM (LED power -> irradiance calibration).

This module only uses the standard library, so the launcher can load it without the
dependencies of the package.

Language:       Python
Contact:        a.ratessoriano@uu.nl
Version:        1.0
'''
#endregion
#endregion

#region libraries
import json
from pathlib import Path
#endregion

#region defaults
PROFILES_FILE = Path(__file__).resolve().with_name("microscopes.json")

#values a profile gets when it does not set them
PROFILE_DEFAULTS = {
    "bridge": "micromanager",
    "mm_config_file": "",
    "channel_readout": None,
    "led_power": None,
    "led_switch": None,
    "startup_properties": [],
    "focus_devices": {},
    "transpose_camera": False,
    "simulated": False,
    "led_calibration": None,
}

#a Micro-Manager profile cannot drive the microscope without these
REQUIRED_MICROMANAGER_KEYS = ["channel_group"]
#endregion


def load_profiles(path=None):
    '''
        Read all microscope profiles.

        Parameters
        ----------
        :param path: (string or Path, optional) profiles file; default microscopes.json next to this module

        Return
        ----------
        :return: (dictionary) {profile key: profile dictionary}, with defaults filled in.
                 Entries whose key starts with '_' are comments and are skipped.
    '''

    path = Path(path) if path else PROFILES_FILE

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError("{0} must contain a JSON object with one entry per microscope.".format(path))

    profiles = {}

    for key, profile in raw.items():

        if str(key).startswith("_"):
            continue

        if not isinstance(profile, dict):
            raise ValueError("Microscope profile '{0}' in {1} must be a JSON object.".format(key, path))

        filled = dict(PROFILE_DEFAULTS)
        filled.update(profile)
        filled.setdefault("name", key)
        filled["key"] = key
        check_types(key, filled, path)
        profiles[key] = filled

    return profiles


def check_types(key, profile, path=PROFILES_FILE):
    '''
        Check the fields every bridge relies on, so a typo in microscopes.json gives a message
        naming the field instead of a crash later on.
    '''

    problems = []

    fd = profile.get("focus_devices")
    if not isinstance(fd, dict) or not all(isinstance(v, str) for v in fd.values()):
        problems.append("'focus_devices' must be an object such as {\"zdrive\": \"ZDrive\", \"pfs_offset\": \"PFSOffset\"}")

    for field in ("transpose_camera", "simulated"):
        if not isinstance(profile.get(field), bool):
            problems.append("'{0}' must be true or false".format(field))

    if not isinstance(profile.get("bridge"), str) or not profile.get("bridge"):
        problems.append("'bridge' must be the name of a microscopeBridge module, e.g. \"micromanager\"")

    cal = profile.get("led_calibration")
    if cal is not None and not isinstance(cal, str):
        try:
            if not isinstance(cal, dict):
                raise ValueError
            float(cal["max_power"])
            fits = cal.get("fits") or {}
            if not isinstance(fits, dict):
                raise ValueError
            for od, coefficients in fits.items():
                float(od)
                if not isinstance(coefficients, list) or not coefficients:
                    raise ValueError
                [float(c) for c in coefficients]
        except (KeyError, TypeError, ValueError):
            problems.append("'led_calibration' must be null, the key of another profile, or "
                            "{\"max_power\": number, \"fits\": {\"<OD>\": [coefficients, highest power first]}}")

    if problems:
        raise ValueError("Microscope profile '{0}' in {1}: {2}.".format(key, path, "; ".join(problems)))


def label(key, profile):
    '''
        Launcher label of a profile: '<bridge>_<key>', or '<bridge>' when the key equals the bridge.
    '''

    bridge = profile.get("bridge", PROFILE_DEFAULTS["bridge"])

    return bridge if key == bridge else "{0}_{1}".format(bridge, key)


def labels(profiles=None):
    '''
        Launcher labels of all profiles, in the order of the file.
    '''

    profiles = load_profiles() if profiles is None else profiles

    return [label(k, p) for k, p in profiles.items()]


def resolve(choice, profiles=None):
    '''
        Turn the microscope chosen in the launcher into its bridge and profile.

        Parameters
        ----------
        :param choice: (string) launcher label, e.g. 'micromanager_PEX' or 'demo'
        :param profiles: (dictionary, optional) profiles from load_profiles()

        Return
        ----------
        :return: (tuple) bridge module name, profile key, profile dictionary with its
                 led_calibration reference (if any) replaced by the calibration itself
    '''

    profiles = load_profiles() if profiles is None else profiles

    for key, profile in profiles.items():
        if label(key, profile) == choice:
            resolved = dict(profile)
            resolved["led_calibration"] = led_calibration(key, profiles)
            return profile["bridge"], key, resolved

    raise ValueError(
        "Unknown microscope '{0}'. Available: {1}. Add a profile for it to {2}.".format(
            choice, ", ".join(labels(profiles)), PROFILES_FILE))


def get_profile(key, profiles=None):
    '''
        Profile by its key (e.g. 'PEX'), with its led_calibration reference resolved, or None.
    '''

    profiles = load_profiles() if profiles is None else profiles

    if key not in profiles:
        return None

    resolved = dict(profiles[key])
    resolved["led_calibration"] = led_calibration(key, profiles)

    return resolved


def led_calibration(key, profiles=None):
    '''
        LED calibration of a profile. A profile may name another profile instead of giving
        its own calibration ("led_calibration": "PEX"); that reference is followed here.

        Return
        ----------
        :return: (dictionary or None) {max_power, fits}, or None when the profile has none
    '''

    profiles = load_profiles() if profiles is None else profiles

    seen = []
    current = key

    while True:

        if current not in profiles:
            raise ValueError("Microscope profile '{0}' takes its led_calibration from '{1}', "
                             "which is not in {2}.".format(key, current, PROFILES_FILE))

        seen.append(current)
        cal = profiles[current].get("led_calibration")

        if isinstance(cal, str):
            if cal in seen:
                raise ValueError("led_calibration references form a loop: {0}".format(" -> ".join(seen + [cal])))
            current = cal
            continue

        return cal


def focus_devices(key, profiles=None):
    '''
        {logical name: Micro-Manager label} of the focus devices of a profile ({} if unknown).
    '''

    profiles = load_profiles() if profiles is None else profiles

    return dict(profiles.get(key, {}).get("focus_devices") or {})


def validate_micromanager(key, profile):
    '''
        Check that a profile has what the Micro-Manager bridge needs, with a message that says
        what to fix in microscopes.json.
    '''

    missing = [k for k in REQUIRED_MICROMANAGER_KEYS if not profile.get(k)]
    problems = ["missing '{0}'".format(k) for k in missing]

    for field in ("channel_readout", "led_power"):
        value = profile.get(field)
        if value is not None and not (isinstance(value, dict) and value.get("device") and value.get("property")):
            problems.append("'{0}' must be null or {{\"device\": ..., \"property\": ...}}".format(field))

    switch = profile.get("led_switch")
    if switch == "power":
        if not profile.get("led_power"):
            problems.append("'led_switch' is 'power' but 'led_power' is not set")
    elif switch is not None and not (isinstance(switch, dict) and switch.get("group") and "on" in switch and "off" in switch):
        problems.append("'led_switch' must be null, \"power\" or {\"group\": ..., \"on\": ..., \"off\": ...}")

    for item in profile.get("startup_properties") or []:
        if not (isinstance(item, dict) and item.get("device") and item.get("property") and "value" in item):
            problems.append("every 'startup_properties' entry needs device, property and value")
            break

    if problems:
        raise ValueError("Microscope profile '{0}' in {1}: {2}.".format(key, PROFILES_FILE, "; ".join(problems)))
