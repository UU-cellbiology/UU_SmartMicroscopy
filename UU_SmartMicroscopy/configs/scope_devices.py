#region Prelude
#region Description
''' DESCRIPTION
Mapping between the logical focus devices offered in the launcher and the real
Micro-Manager device labels of each setup.

A z-stack can be driven either by the stepper motor of the stage ("zdrive") or by the
piezo / perfect-focus offset ("pfs_offset"). Micro-Manager selects which one is used
through the "Core"-"Focus" property, so switching between them means setting that
property to the right DEVICE LABEL.

The launcher stores the Micro-Manager label itself in z_device, choosing from the focus
devices of the selected microscope profile (configs/microscopes.json > focus_devices), so a
label is passed through unchanged. The profile's focus_devices only translate the older
logical values 'zdrive' / 'pfs_offset' that saved configurations may still contain.

Language:       Python
Contact:        a.ratessoriano@uu.nl
Git:            https://github.com/UU-cellbiology/FeedbackMicroscopy
Version:        1.0
'''
#endregion
#endregion

#region libraries
import yaml                                                                             # parse mappings the launcher saved as text
from . import microscopes                                                               # microscope profiles (microscopes.json)
#endregion

#region defaults
'''
The Micro-Manager labels of the logical z devices of each microscope are the focus_devices of
its profile in configs/microscopes.json, e.g. PEX: TIZDrive / TIPFSOffset.
'''

#logical options offered to the user
Z_DEVICES = ['zdrive', 'pfs_offset']
Z_MODES = ['absolute', 'relative']
#endregion


def resolve_focus_device(scope_type, z_device, overrides=None):
    '''
        Translate a logical z device into the Micro-Manager device label for this setup.

        Parameters
        ----------
        :param scope_type: (string) microscope profile in use, e.g. 'PEX' or 'OPTO'
        :param z_device: (string) Micro-Manager focus device label, as chosen in the launcher,
                         or a legacy logical name from Z_DEVICES
        :param overrides: (dictionary or None) yaml-provided {logical_name: mm_label} map,
                          which takes precedence over the profile's focus_devices

        Return
        ----------
        :return: (string) Micro-Manager device label, or '' if the device is unknown,
                 in which case the caller should keep whatever Core-Focus already points at.
    '''

    if not z_device:
        return ''

    #the launcher saves nested mappings as text, e.g. "{'zdrive': 'ZDrive'}", so parse that
    #back. Left as a string, "z_device in overrides" would be a SUBSTRING test that passes,
    #and overrides[z_device] would then raise TypeError.
    if isinstance(overrides, str):
        try:
            overrides = yaml.safe_load(overrides)
        except yaml.YAMLError:
            overrides = None
    if not isinstance(overrides, dict):
        overrides = None

    #yaml override wins, so a setup can be corrected without a code change
    if overrides and z_device in overrides and overrides[z_device]:
        return str(overrides[z_device])

    #legacy logical names ('zdrive' / 'pfs_offset') map to this setup's label
    if z_device in Z_DEVICES:
        return microscopes.focus_devices(scope_type).get(z_device, '')

    #anything else is already a Micro-Manager label, chosen from the per-microscope dropdown
    #in the launcher (the focus_devices of the profile in microscopes.json)
    return str(z_device)


def describe_focus_device(scope_type, z_device, overrides=None):
    '''
        Human-readable description used in error messages when the configured z device
        disagrees with the one stored in the position list.

        Parameters
        ----------
        :param scope_type: (string) microscope in use
        :param z_device: (string) logical device
        :param overrides: (dictionary or None) yaml-provided mapping

        Return
        ----------
        :return: (string) e.g. "zdrive (MM label 'ZDrive')"
    '''

    label = resolve_focus_device(scope_type, z_device, overrides)

    if not label:
        return "{0} (no Micro-Manager label configured)".format(z_device)

    return "{0} (MM label '{1}')".format(z_device, label)
