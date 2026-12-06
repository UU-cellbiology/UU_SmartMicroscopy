#region Prelude
#region Description
''' DESCRIPTION
Reading of the two files that a multi-position experiment needs and that the launcher does
NOT create:

    PositionList.pos ... Micro-Manager stage position list (Stage Position List > Save As)
    RoiSet.zip       ... Fiji ROI set, naming the structures of interest per position

Both are read from the experiment folder (folder_name). Every model that supports multiple
positions uses these helpers, so the file format, the naming scheme and the error messages
stay in one place.

NOTE: roifile is imported inside load_rois, not at module level, so a model that is not
running a multi-position experiment still imports on a machine without roifile.

Language:       Python
Contact:        a.ratessoriano@uu.nl
Git:            https://github.com/UU-cellbiology/FeedbackMicroscopy
Version:        1.0
'''
#endregion
#endregion

#region libraries
import json
import os
import re
#endregion


def read_position_devices(stage_position):
    '''
        Extract the XY coordinates, the focus coordinate and the focus device label of one
        entry of a Micro-Manager position list.

        The devices are matched BY ROLE rather than by their index in DevicePositions: a
        two-axis entry is the XY stage and a one-axis entry is the focus drive, so a list
        saved in a different device order is still read correctly.

        Parameters
        ----------
        :param stage_position: (dictionary) one element of map.StagePositions.array

        Return
        ----------
        :return: (tuple) [x,y] coordinates, z coordinate, focus device label
    '''

    label = str(stage_position['Label']['scalar'])
    xy, z, focusDevice = None, 0.0, ''

    for dev in stage_position['DevicePositions']['array']:
        coords = dev['Position_um']['array']
        name = str(dev['Device']['scalar'])

        if len(coords) >= 2 and xy is None:
            #two axes: the XY stage
            xy = [coords[0], coords[1]]
        elif len(coords) == 1 and not focusDevice:
            #one axis: the focus drive (z drive or piezo / pfs offset)
            z = coords[0]
            focusDevice = name

    if xy is None:
        raise ValueError(
            "Position '{0}' in the position list has no XY stage coordinates.".format(label))

    return xy, z, focusDevice


def load_position_list(folder, model_name='This experiment', filename='PositionList.pos'):
    '''
        Read the Micro-Manager position list of a multi-position experiment.

        Parameters
        ----------
        :param folder: (string) experiment folder, i.e. folder_name
        :param model_name: (string) model asking for the file, used in the error message
        :param filename: (string) name of the position list inside the folder

        Return
        ----------
        :return: (tuple)
            positions     ... (dictionary) label (lower case) -> {'label', 'coo' [x,y,z], 'FocusDevice'},
                              in the order of the file
            coordinates   ... (list of lists) [x,y,z] per position, for gv.positions
            focus_device  ... (string) Micro-Manager label of the focus device of the list
    '''

    path = os.path.join(folder, filename)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            "{0} needs a Micro-Manager position list at:\n    {1}\n"
            "Create it in Micro-Manager (Stage Position List > Save As) and store it in the "
            "experiment folder before starting.".format(model_name, path))

    with open(path) as f:
        posList = json.load(f)

    positions, coordinates, focus_device = {}, [], ''

    for entry in posList['map']['StagePositions']['array']:
        label = str(entry['Label']['scalar'])
        xy, z, device = read_position_devices(entry)

        positions[label.lower()] = {'label': label,
                                    'coo': [xy[0], xy[1], z],
                                    'FocusDevice': device}
        coordinates.append([xy[0], xy[1], z])

        if focus_device == '':
            focus_device = device
        elif device and device != focus_device:
            #a mixed position list cannot be acquired as one z-stack
            raise ValueError(
                "The position list mixes focus devices: position '{0}' uses '{1}' while an "
                "earlier position uses '{2}'. Rebuild the position list with a single focus "
                "device.".format(label, device, focus_device))

    if not positions:
        raise ValueError("The position list at {0} contains no stage positions.".format(path))

    return positions, coordinates, focus_device



def cell_number(parts, name, path, scheme, cell_part=1):
    '''
        Read the cell number out of a ROI name.

        The number is what identifies a cell, so it must be in the name: the order of the ROIs
        inside RoiSet.zip is NOT used. Any text around the digits is ignored, so 'cell3', 'c3'
        and '3' all mean cell 3.

        Parameters
        ----------
        :param parts: (list of strings) the '_' separated parts of the ROI name
        :param name: (string) full ROI name, used in the error message
        :param path: (string) path of the ROI set, used in the error message
        :param scheme: (string) naming scheme, quoted in the error message
        :param cell_part: (int) index of the part that holds the cell number

        Return
        ----------
        :return: (int) cell number
    '''

    digits = re.findall(r'\d+', parts[cell_part])

    if not digits:
        raise ValueError(
            "ROI '{0}' in {1} does not number its cell: the part after the position label "
            "('{2}') contains no digits. Name the ROIs {3} and number the cells across the "
            "whole set, e.g. pos1_cell1, pos1_cell2, pos2_cell3.".format(
                name, path, parts[cell_part], scheme))

    #the last group of digits, so a prefix like 'cell' or 'c' may be anything
    return int(digits[-1])


def load_rois(folder, known_labels, model_name='This experiment', filename='RoiSet.zip',
              min_parts=2, scheme='<position>_<cell>', cell_part=1):
    '''
        Read a Fiji ROI set, group the ROIs by position and order them by cell number.

        Every ROI name starts with the label of the position it belongs to, followed by the
        number of the cell it describes, so the same file describes all positions. The NUMBER
        decides which cell a ROI is and which entry of the per-cell lists of the configuration
        it uses - the order of the ROIs in the ROI manager is irrelevant, and a ROI set may be
        re-sorted or extended without changing the experiment.

        The numbers are counted across the whole ROI set, not per position: with two cells at
        the first position and three at the second, the cells are 1..5 (or 0..4 - the first
        number may be anything). A number is therefore refused when it is used at two
        positions. Gaps are allowed; what counts is the order of the numbers.

        Parameters
        ----------
        :param folder: (string) experiment folder, i.e. folder_name
        :param known_labels: (iterable of strings) position labels of the position list
        :param model_name: (string) model asking for the file, used in the error message
        :param filename: (string) name of the ROI set inside the folder
        :param min_parts: (positive int) number of '_' separated parts the name must have
        :param scheme: (string) naming scheme, quoted in the error messages
        :param cell_part: (int) index of the name part that holds the cell number

        Return
        ----------
        :return: (dictionary) label (lower case) -> list of ROIs of that position, sorted by
                 cell number. Every ROI is a dictionary with
                    'name'  ... full ROI name
                    'parts' ... the '_' separated parts of the name
                    'cell'  ... (int) cell number as written in the name
                    'index' ... (int) 0-based rank of that number in the whole set, i.e. the
                                entry of the per-cell lists this cell uses
                    'role'  ... (string) whatever follows the cell number, lower case, used by
                                models with more than one ROI per cell (e.g. 's'/'n')
                    'x','y' ... centre of the ROI, column and row
                    'a'     ... half the larger side of the ROI
    '''

    path = os.path.join(folder, filename)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            "{0} needs a Fiji ROI set at:\n    {1}\n"
            "Draw one ROI per structure, name them {2}, and save them with the ROI Manager "
            "(More >> Save...) into the experiment folder.".format(model_name, path, scheme))

    #imported here so models that do not read ROIs still work without roifile installed
    from roifile import roiread

    #the position list fixes the order of the positions themselves
    ordered = [str(k).lower() for k in known_labels]
    known = set(ordered)
    grouped = {k: [] for k in ordered}
    entries = []

    for roi in roiread(path):
        parts = str(roi.name).split('_')

        if len(parts) < min_parts:
            raise ValueError(
                "ROI '{0}' in {1} does not follow the required naming scheme {2}.".format(
                    roi.name, path, scheme))

        label = parts[0].lower()

        if label not in known:
            raise ValueError(
                "ROI '{0}' refers to position '{1}', which is not in the position list. "
                "Known positions: {2}.".format(roi.name, parts[0], sorted(known)))

        entries.append({
            'name': str(roi.name),
            'parts': parts,
            'cell': cell_number(parts, roi.name, path, scheme, cell_part),
            'role': '_'.join(parts[cell_part + 1:]).lower(),
            'position': label,
            'x': (roi.right + roi.left) / 2,          #column
            'y': (roi.top + roi.bottom) / 2,          #row
            'a': max([roi.right - roi.left, roi.top - roi.bottom]) // 2,
        })

    #the numbers run across the whole set, so one number belongs to exactly one position
    owner = {}

    for e in entries:
        first = owner.setdefault(e['cell'], e)

        if first['position'] != e['position']:
            raise ValueError(
                "ROIs '{0}' and '{1}' in {2} both call their cell {3}, but they are at "
                "different positions. The cells are numbered across the WHOLE ROI set, not per "
                "position: with 2 cells at the first position and 3 at the second, name them "
                "cell1, cell2 and cell3, cell4, cell5.".format(
                    first['name'], e['name'], path, e['cell']))

    #...and every structure of a cell is described once
    seen = {}

    for e in entries:
        key = (e['cell'], e['role'])

        if key in seen:
            raise ValueError(
                "ROIs '{0}' and '{1}' in {2} describe the same structure of cell {3}. Give "
                "every cell its own number.".format(seen[key], e['name'], path, e['cell']))

        seen[key] = e['name']

    #the number in the name, not the place in the file, gives the cell its index
    numbers = sorted(owner.keys())
    rank = {n: i for i, n in enumerate(numbers)}

    if numbers and numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        print('[POSITIONS] NOTE: the cell numbers {0} are not consecutive. They are used in '
              'that order, so cell {1} takes the first entry of the per-cell lists and cell '
              '{2} the last one.'.format(numbers, numbers[0], numbers[-1]))

    for e in sorted(entries, key=lambda e: (rank[e['cell']], e['role'])):
        e['index'] = rank[e['cell']]
        grouped[e['position']].append(e)

    return grouped
