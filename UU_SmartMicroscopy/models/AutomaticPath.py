#region Libraries
import numpy as np                                                                      # Pytho's backbone - math
import csv                                                                              # save data in .csv format
from scipy import ndimage
import importlib
from ..configs import functions                                                                        # Tailored-made functions
from ..configs import globVars as gv                                                    # shared stage position
from ..configs import positions as position_files                                       # PositionList.pos / RoiSet.zip
from .abstract_model import AbstractModel
#endregion 

#default number of points used when the user did not specify one in path_pos
DEFAULT_PATH_POINTS = 60


def normalize_path_param(path_param):
    '''
        Bring one path_pos entry into the canonical form [center, [rx, ry], n_points].

        The shapes differ per path type: a circle only needs one radius, while a square
        accepts a pair so it can be rectangular. Writing the yaml for one and selecting the
        other used to crash - the circle broadcasting a 2-element radius against n_points
        angles, the square subscripting a scalar radius - and a path_pos without a third
        element raised IndexError before any of that. Rather than forcing the user to
        remember which form belongs to which type, accept both and adapt:
            - a scalar radius becomes [r, r], so a square built from it is simply a square
            - a pair used by a single-radius path keeps its first value
            - a missing point count falls back to DEFAULT_PATH_POINTS

        Parameters
        ----------
        :param path_param: (list) raw entry from path_pos, e.g. [[x,y], r] or [[x,y], [rx,ry], n]

        Return
        ----------
        :return: (tuple) center (np.array), radius (list of 2 floats), n_points (int)
    '''

    if path_param is None:
        return np.array([0,0]), [1,1], DEFAULT_PATH_POINTS

    if len(path_param) < 2:
        raise ValueError('path_pos entry {0} is incomplete: expected at least [center, radius], '
                         'e.g. [[500,500], 100] or [[500,500], [100,200], 60].'.format(path_param))

    center = np.array(path_param[0])

    #accept a scalar radius or an [rx, ry] pair, whatever the path type needs
    radius = path_param[1]
    if np.isscalar(radius):
        radius = [radius, radius]
    else:
        radius = list(radius)
        if len(radius) == 1:
            radius = [radius[0], radius[0]]
        elif len(radius) > 2:
            radius = radius[:2]

    #point count is optional
    if len(path_param) >= 3 and path_param[2]:
        n_points = int(path_param[2])
    else:
        n_points = DEFAULT_PATH_POINTS

    return center, radius, n_points


class MigrationCell():
    def __init__(self,path_type,path_param):
        '''
            One cell following one path.

            Parameters
            ----------
            :param path_type: (string) shape of the path to follow
            :param path_param: (list) [center, radius, n_points]; radius may be a scalar or a pair
        '''

        self.path_param = path_param

        self.maskReady = False

        self.mask_area = 0

        self.direction = 1
        self.changedirection = True #another way of collision avoidance

        #loop control: variables to change parameters (e.g. LED intensity) after certain loops
        self.smart_loop_parameters = {
            "loop_number" : -1,                  #loop counter, starting from -1 so we increase it for the first step and start from 0.
            "start_id" : 0                      #starting id of the path
        }

        #controlled parameters - parameters related to the control of the cell
        self.controlled_parameters = {
            "direction": np.array([0,0]),       #vector pointing in the direction from centroid of cell to closest point of path
            "shape": 1.2,                       #angular width for the illuminated area
            "id": np.array([0,0]),              #position to take as a reference to select segmented cell
            "id_set": False,                    #flag to set new id of the cell 
            "path_set": False                   #flag to set new mod_image
        }

        #internal parameters for the model
        self.internal_parameters = {
            "centroid": np.array([0,0]),        #position of cell's centroid
            "segment_id": 1,                    #label/id of the segment to consider
            "path": self.create_path(path_type),         #defined path to follow 
            "pp_id": None,                      #path point ID - point of the path closest to the cell
            "L2": 0                             #distance to next point to decide if new step is needed
        }

    def create_path(self,path_type='circle'):
        '''
            Create the path to follow. This is called when creating an object from the class.
            There are 3 types of paths: circle, square, and line.
            To be done? path from file, center/radius/number of line.

            Parameters
            ----------
            :param path_type: (string, default 'square') choose between 'circle' for a circle, 'square' for a square, and 'line' for a line.

            Return
            ----------
            :return: (numpy array) array with indexes (both in x and y) of the points in the path.
        '''

        #check if we have input from user.
        #radius is always normalized to a [rx, ry] pair here: single-radius paths take rx,
        #rectangle-capable paths take both, so either yaml spelling works for any path type.
        center, radius_xy, n_points = normalize_path_param(self.path_param)
        radius = radius_xy[0]

        #draw a circular path
        if path_type=='circle' or (path_type is None):

            #define parameters for circle (center, radius, number of points, angles of circle)
            angles = np.arange(0,2*np.pi,2*np.pi/n_points)

            #debug to check if number of points match
            assert angles.shape[0] == n_points

            #create an array with 2 arrays corresponding to the two indexes for the circle, and calculate positions
            path = np.ones((n_points,2))
            path[:,0] = center[0] + radius * np.cos(angles)
            path[:,1] = center[1] + radius * np.sin(angles)

            #return array of indexes for the circle
            return path
        
        #draw a square path
        elif path_type=='square':

            #create an array with 2 arrays corresponding to the two indexes for the square
            path = np.ones((n_points,2))

            #get an array with 4 elements, each of them containing an array of 2 elements corresponding to the indexes of the vertices of the square
            #radius_xy is always a pair, so a scalar radius in the yaml yields a true square
            vertices = np.tile(center,(4,1)) + np.array([[radius_xy[0],radius_xy[1]],[-radius_xy[0],radius_xy[1]],[-radius_xy[0],-radius_xy[1]],[radius_xy[0],-radius_xy[1]]])

            #iterate the vertices and the side of the square
            for i in range(4):
                for j in range(int(n_points/4)):

                    #get index of the path to update
                    index = i*int(n_points/4) + j

                    #update value of the path based on which side it is iterating (from vertice to vertice)
                    path[index] = vertices[i] + 4 * j * (vertices[((i+1) % 4)] - vertices[i]) / n_points

            #return array of indexes for the square
            return path 
        
        #draw a triangle path
        elif path_type=='triangle':
            angles = [np.pi/3,np.pi,5*np.pi/3]
            x0 = center[0]
            y0 = center[1] + radius
            n = n_points//3
            L = 2*radius/np.sin(angles[0])
            path = np.ones((n*3,2))
            ii = 0
            for i in range(3):
                for j in range(n):
                    # print(ii)
                    path[ii,0] = x0+(j*L/n)*np.cos(angles[i])
                    path[ii,1] = y0-(j*L/n)*np.sin(angles[i])
                    ii+=1
                x0 = x0+(L)*np.cos(angles[i])
                y0 = y0-(L)*np.sin(angles[i])
            #return array of indexes for the square
            return path 
        
        #draw a line path
        elif path_type=='line':

            #define parameters for line (start, edges, number of points, position in Y-axis)
            startx = 650
            leftx = 250
            rightx = 1050
            numPoints = 5
            yVal = 515
            
            #create the line coordinates
            intervalx = (startx-leftx)/(numPoints-1)
            x1 = np.arange(startx,leftx-intervalx,-intervalx)
            x2 = np.arange(startx, rightx+intervalx,intervalx)
            x = np.concatenate((x1,x2), axis=0)
            y = np.repeat(yVal,numPoints*2)

            #restructure to format for interface
            path = np.vstack((x,y)).T  

            #return array of indexes for the line
            return path
        
        #draw a line path
        elif path_type=='hline':

            #define parameters for line (start, edges, number of points, position in Y-axis)
            x0 = center[0]
            y0 = center[1] - radius

            #get arrays
            y = np.linspace(y0,y0+2*radius,n_points//2)
            x = np.ones(2*(n_points//2))*x0
            y = np.append(y,np.flipud(y))

            #restructure to format for interface
            path = np.vstack((x,y)).T  

            #return array of indexes for the line
            return path
        
        #draw a line path
        elif path_type=='vline':

            #define parameters for line (start, edges, number of points, position in Y-axis)
            x0 = center[0] - radius
            y0 = center[1]

            #get arrays
            x = np.linspace(x0,x0+2*radius,n_points//2)
            y = np.ones(2*(n_points//2))*y0
            x = np.append(x,np.flipud(x))

            #restructure to format for interface
            path = np.vstack((x,y)).T  

            #return array of indexes for the line
            return path

        #if the path_type is not available, try reading from file or restart with circle
        else:

            #try reading file
            try: 
                path = []
                with open(path_type, 'r', newline='') as csvfile:
                    csvreader = csv.reader(csvfile, delimiter='\t', quoting=csv.QUOTE_MINIMAL)
                    for row in csvreader:
                        tmp = [int(float(item)) for item in row]
                        path.append([tmp[1],tmp[0]])
                path = np.array(path)

                #center
                x = min(path[:,0])
                y = min(path[:,1])
                w = max(path[:,0])-min(path[:,0])
                h = max(path[:,1])-min(path[:,1])

                #scale by width
                scale = 2*radius/(w)
                x0 = center[0]-radius
                y0 = center[1]-(h*scale/2)

                #path scaled
                for i in range(len(path)):
                    path[i,0] = x0+(path[i,0]-x)*scale
                    path[i,1] = y0+(path[i,1]-y)*scale
                return path
                
            #continue with circle
            except:
                print('Path type not recognize, changing to circle instead. Select between \'circle\' and \'square\' or type file name.')
                return self.create_path('circle')

class AutomaticPath(AbstractModel):
    def __init__(self,im_height,im_width,functionalities=None):
        '''
            Model that automatically illuminates the cell edge in a set direction. 
            This control is based solely on the closest path from center of cell to follow the defined path. 

            Parameters
            ----------
            :param im_height: (positive int) height of the processed image
            :param im_width: (positive int) width of the processed image
            :param functionalities: (dictonary) extra functions for every model. For now: list of loops and their LED power and initial LED power
        '''

        #create variables for processed image (empty array image & modulator image, flag for area_check)
        self.processed_image = np.zeros((im_height,im_width))
        self.processed_image_list = [np.zeros((im_height,im_width))]
        self.mod_image = np.zeros((684,608))
        self.file = None

        #get segmentation class
        models_module = importlib.import_module('UU_SmartMicroscopy.segmentation.{}'.format(functionalities['segmentation']))
        class_ = getattr(models_module, functionalities['segmentation'])
        self.model = class_()

        #get controller class
        models_module = importlib.import_module('UU_SmartMicroscopy.Controllers.{}'.format(functionalities['controller']))
        class_ = getattr(models_module, 'Direction_controller')
        self.controller = class_()

        #Assign valaues from functionalities. Assign default of no input
        if functionalities is not None:
            self.led_power = functionalities['init_power']
            power_array = functionalities['power_array']
            path_type = functionalities['path_type']
            self.path_param = functionalities['path_pos']
            self.cellSize = functionalities['cell_size']
            self.IlluminationType = functionalities['illumination_type']
            self.ringnumber = functionalities['number_of_rings'] if 'wavegradient' in self.IlluminationType else 1
            self.cellSize = functionalities['cell_size']
            self.avoidCollision = functionalities['avoidCollision']
            if not power_array:
                power_array = [[np.inf,0,0]]
            if not self.cellSize:
                self.cellSize = [250,250]
            self.wh = self.cellSize[0]//2
            self.hh = self.cellSize[1]//2
            self.edgeWidth = functionalities['edge_width']
        else:
            self.led_power = 1
            power_array = [[np.inf,0,0]]
            self.path_param = None
            path_type = []
            self.wh, self.hh = 250,250
            self.edgeWidth = 20
            self.avoidCollision = True

        #if type is a single word and not a list, make it a list
        if type(path_type)==type(''):
            path_type = [path_type]


        #only Edge_pointer can shape the illumination; Circle_pointer always draws a plain disc.
        #Say so out loud instead of silently discarding what the user configured.
        if functionalities['controller'] != 'Edge_pointer':
            overridden = sorted({t for t in self.IlluminationType if t != 'solid'})
            if overridden:
                print("[MIGRATION] WARNING: controller '{0}' only supports solid illumination. "
                      "Ignoring illumination_type {1} and using 'solid' for every cell. "
                      "Select 'Edge_pointer' to use gradient/wavegradient.".format(
                          functionalities['controller'], overridden))
            for i in range(len(self.IlluminationType)):
                self.IlluminationType[i] = 'solid'

        #parameters for control - commands relating the GUI to the control model!
        self.parameter_controls = {
            "double_left": None,                #position of double left click - position of new selected cell
            "double_left_set": "path_set",      #double left click boolean - set a new dmd image
            "textbox": "shape",                 #ill-shape text input: change width of illuminated area
            "right": "id",                      #position of right click - position of initial box
            "right_set": "id_set"               #riht click boolean - flag to change selected cell
        }

        
        #controlled parameters - parameters related to the control of the cell
        self.controlled_parameters = {
            "shape": 1.0,                       #angular width for the illuminated area XXX
            "id": np.array([0,0]),              #position to take as a reference to select segmented cell
            "id_set": False,                    #flag to set new id of the cell 
            "path_set": False                   #flag to set new mod_image
        }

        #create cell objects same number as paths
        self.cells = []
        for i in range(len(path_type)):
            cell = MigrationCell(path_type[i],self.path_param[i])
            self.cells.append(cell)

        #loop control: variables to change parameters (e.g. LED intensity) after certain loops
        self.smart_loop_parameters = {
            "loopsNpower" : power_array,        #array of tuples to change LED power after certain loops. First element of tuple is loops, second is power. Must be in increasing order of loops
        }

        #define cell to be selected!
        self.num_cells = len(path_type)
        self.current_cell = 0

        #array of boxes for SAM
        self.setup_array = []
        self.wavesModUI = []
        self.wavesDisplay = None

        n=100
        s = np.arange(3, n, 2)
        for m in range(3, int(n ** 0.5)+1, 2):
            if s[(m-3)//2]:
                s[(m*m-3)//2::m]=0
        self.primes=np.r_[2, s[s>0]]

        #Multi-position support, opt-in with use_positions. The cells then come from RoiSet.zip
        #(one ROI per cell) instead of from clicking, and every position keeps its own cells,
        #paths, segmentation boxes and data files. The pulsed illumination per position is the
        #bridge's inCycles loop, which only needs gv.positions to exist.
        self.use_positions = bool(functionalities.get('use_positions', False)) if functionalities else False
        self.positions = {}
        self.pos_states = {}
        self.pos = None
        self.halves = []

        if self.use_positions:
            self.setup_positions(functionalities, path_type, im_height, im_width)

        #drop menu GUI list
        self.menu_list = [
            "Unassigned",
            "Begin controller",
            "Unassigned",
            "Select region"
        ]
        
        #print click order - only when the cells are selected by hand; with use_positions they
        #come from the ROI set and there is nothing to click
        if not self.use_positions:
            print('---MIGRATION EXPERIMENTS---')
            print('TO SEGMENT: first right click the cell. once the segmentation is correct, double left click the cell.')

    def setup_positions(self, functionalities, path_type, im_height, im_width):
        '''
            Build the per-position state of a multi-position experiment from the two files that
            are prepared by hand in the experiment folder:

                PositionList.pos ... where to go
                RoiSet.zip       ... which cells to steer there, one ROI per cell, named
                                     <position>_<cell>

            The cells are numbered in the ROI NAMES, across the whole set and not per
            position: with 2 cells at the first position and 3 at the second the names are
            pos1_cell1, pos1_cell2, pos2_cell3, pos2_cell4, pos2_cell5. Cell k then takes
            entry k of the per-cell lists (path_type, path_pos, illumination_type), reused
            cyclically if they are shorter. The order of the ROIs inside the file plays no
            role, so the ROI manager may be re-sorted freely.

            Parameters
            ----------
            :param functionalities: (dictionary) model inputs, must contain folder_name
            :param path_type: (list of strings) path shape per cell
            :param im_height: (positive int) height of the processed image
            :param im_width: (positive int) width of the processed image
        '''

        folder = functionalities['folder_name']

        self.positions, coordinates, focus_device = position_files.load_position_list(
            folder, 'AutomaticPath')

        rois = position_files.load_rois(folder, self.positions.keys(), 'AutomaticPath',
                                       min_parts=2, scheme='<position>_<cell>')

        #the bridge drives the multi-position acquisition and the pulses from these
        gv.positions = coordinates
        gv.focusDevice = focus_device

        total = sum(len(rois[label]) for label in self.positions)

        if total == 0:
            raise ValueError(
                'RoiSet.zip holds no ROI for any position of the position list. Name one ROI '
                'per cell as <position>_<cell>, using the labels of PositionList.pos.')

        if total != len(path_type):
            print('[MIGRATION] NOTE: {0} ROI(s) but {1} entry/entries in path_type - the '
                  'per-cell lists are reused cyclically.'.format(total, len(path_type)))

        for label in self.positions:

            cells, boxes, halves, illumination, numbers = [], [], [], [], []

            for roi in rois[label]:

                #which cell this is comes from the number in the ROI name (<position>_<cell>),
                #not from the order of the ROIs in the file
                k = roi['index']

                cell = MigrationCell(path_type[k % len(path_type)],
                                     self.path_param[k % len(self.path_param)])

                #the ROI replaces the right click: the cell starts selected, at the ROI centre
                cell.internal_parameters["centroid"] = np.array([int(roi['y']), int(roi['x'])])
                cell.maskReady = False
                cells.append(cell)

                half = int(roi['a']) if roi['a'] else max(self.wh, 1)
                halves.append(half)
                boxes.append([int(roi['x']) - half, int(roi['y']) - half,
                              int(roi['x']) + half, int(roi['y']) + half])

                illumination.append(self.IlluminationType[k % len(self.IlluminationType)])
                numbers.append(roi['cell'])

            self.pos_states[label] = {
                'cells': cells,
                'num_cells': len(cells),
                'current_cell': max(len(cells) - 1, 0),
                'setup_array': boxes,
                'halves': halves,
                'illumination': illumination,
                'numbers': numbers,
                'processed_image_list': [np.zeros((im_height, im_width)) for _ in range(max(len(cells), 1))],
                'listOfMasks': [],
                'wavesModUI': [],
                'wavesDisplay': None,
                'file': None,
            }

        #there is nothing to click, so control starts straight away
        self.controlled_parameters["path_set"] = True

        self.pos = next(iter(self.positions))
        self.load_position_state(self.pos)

        print('---MIGRATION EXPERIMENTS: {0} position(s), {1} cell(s)---'.format(
            len(self.positions), total))

        for label in self.positions:
            state = self.pos_states[label]
            print('   {0}: cell(s) {1} -> entry/entries {2} of the per-cell lists, '
                  'illumination {3}'.format(
                      self.positions[label]['label'], state['numbers'],
                      [roi['index'] for roi in rois[label]], state['illumination']))

    def load_position_state(self, label):
        '''
            Make the cells of one position the ones the model works on.

            Parameters
            ----------
            :param label: (string) position label, lower case
        '''

        state = self.pos_states[label]

        self.cells = state['cells']
        self.num_cells = state['num_cells']
        self.current_cell = state['current_cell']
        self.setup_array = state['setup_array']
        self.halves = state['halves']
        self.IlluminationType = state['illumination']
        self.processed_image_list = state['processed_image_list']
        self.listOfMasks = state['listOfMasks']
        self.wavesModUI = state['wavesModUI']
        self.wavesDisplay = state['wavesDisplay']
        self.file = state['file']

    def store_position_state(self, label):
        '''
            Keep what the model has for one position before switching to another.

            Parameters
            ----------
            :param label: (string) position label, lower case
        '''

        self.pos_states[label].update({
            'cells': self.cells,
            'num_cells': self.num_cells,
            'current_cell': self.current_cell,
            'setup_array': self.setup_array,
            'halves': self.halves,
            'illumination': self.IlluminationType,
            'processed_image_list': self.processed_image_list,
            'listOfMasks': getattr(self, 'listOfMasks', []),
            'wavesModUI': self.wavesModUI,
            'wavesDisplay': self.wavesDisplay,
            'file': self.file,
        })

    def select_position(self):
        '''
            Point the model at the position the stage is at.

            The stage position is matched to the nearest entry of the position list. A stage position that matches none of them keeps the current one, so a
            move in progress cannot mix the cells of two positions.
        '''

        target = self.pos

        for label, info in self.positions.items():
            if (info['coo'][0] // 10 == gv.stagePos[0] // 10
                    and info['coo'][1] // 10 == gv.stagePos[1] // 10):
                target = label
                break

        if target == self.pos:
            return

        self.store_position_state(self.pos)
        self.load_position_state(target)
        self.pos = target

    def update_tracking_boxes(self):
        '''
            Re-centre each segmentation box on the centroid the controller just measured.

            With several positions the segmenter is shared, so its own region tracking
            (updateRegions) cannot follow one position without losing the others. The boxes
            are therefore tracked here, per position.
        '''

        for i, cell in enumerate(self.cells):

            if i >= len(self.setup_array) or i >= len(self.halves):
                break

            centroid = cell.internal_parameters["centroid"]
            row, col = int(centroid[0]), int(centroid[1])
            half = self.halves[i]

            self.setup_array[i] = [col - half, row - half, col + half, row + half]

    def process_step(self, cam_image):
        '''
            Image processing of the camera image.
            No return value, just changes the internal variable processed_image. 
            This segments the image into the selected cell and saves the centroid's position and label.

            Parameters
            ----------
            :param cam_image: (2D array uint8) image collected from camera
        '''

        #several positions: switch to the cells of the position the stage is at and segment
        #them from the boxes tracked in update_tracking_boxes
        if self.use_positions:

            self.select_position()

            self.model.setImage(image=cam_image[np.newaxis])
            self.model.setup(np.array(self.setup_array))
            self.model.run()
            self.processed_image_list = self.model.getResult()

            return

        #segment cells in image
        if self.model.getRegions().shape[0] > 0:
            x = self.model.getRegions()[0]
            self.model.setImage(image=cam_image[np.newaxis])
            self.model.run()
            if not self.cells[self.current_cell].maskReady: #XXX sure?
                self.model.updateRegions(square=False)
            new_segmentation = self.model.getResult() # returns an N x h x w binary segmentation. XXX remember np.int32()
        else:
            new_segmentation = [np.zeros_like(cam_image)]

        #update processed_image
        self.processed_image_list = new_segmentation
    
    def controller_step(self):
        '''
            This function wraps all the controll processing and in the end sets the new mod_image. 
            It gets the point of the path closest to the centroid and calculate the new modulator image based on this and the shape.
            XX controller_step and create_directed_pattern are too mixed. For next version they have to be properly separated.
        '''

        #stay on the position the stage is at (process_step may have been called for another one)
        if self.use_positions:
            self.select_position()

        #for current segmenting cell
        #if flag of path_set is on, get the (new) point in the path closest to the centroid of the cell
        if self.controlled_parameters["path_set"]:
            
            #If right click already pressed, get coordinate of cell, get centroid, and continue
            if self.cells[self.current_cell].maskReady:
                self.cells[self.current_cell].internal_parameters["centroid"] = self.controlled_parameters["id"]
                self.cells[self.current_cell].maskReady = False
                dump = self.create_directed_pattern(self.controlled_parameters["shape"],self.current_cell)
                self.cells[self.current_cell].internal_parameters["pp_id"] = None
                print('[CELL {0}] Setting segmented cell...'.format(self.current_cell))
            
        #should we consider all or only until current cell?
        if len(self.setup_array)==self.num_cells:
            cells_ready = self.num_cells
        else:
            cells_ready = self.current_cell+1

        #run traffic lights
        if cells_ready>1 and self.avoidCollision:
            viewCells,collision = self.traffic_light()
        else:
            viewCells = np.array(0)
            collision = []


        #iterating for every cell
        cell_images = []
        for n_cell in range(cells_ready):
            if self.controlled_parameters["path_set"]:
            
                #get number of points of the set path
                n_points = self.cells[n_cell].internal_parameters["path"].shape[0]

                #if there is no id for the path, create one
                if self.cells[n_cell].internal_parameters["pp_id"] is None:

                    #set initial "infinite" distance
                    self.cells[n_cell].internal_parameters["pp_id"] = 1
                    diffs = self.cells[n_cell].internal_parameters["path"] - self.cells[n_cell].internal_parameters["centroid"]   # (n_points, 2)
                    dists = np.sum(diffs ** 2, axis=1)
                    self.cells[n_cell].internal_parameters["pp_id"] = np.argmin(dists)

                    #print current point path id and save 
                    print("[CELL {0}] start id:".format(self.current_cell), self.cells[n_cell].internal_parameters["pp_id"])
                    self.cells[n_cell].smart_loop_parameters["start_id"] = self.cells[n_cell].internal_parameters["pp_id"]
                
                    #check number of loops to change LED power
                    self.smart_loop(n_cell)

                #get next point in path (circular) and calculate distance to centroid
                check_id = (self.cells[n_cell].internal_parameters["pp_id"] + 1*self.cells[n_cell].direction) % n_points
                temp = self.cells[n_cell].internal_parameters["path"][check_id] - self.cells[n_cell].internal_parameters["centroid"] 
                temp = np.dot(temp, temp)

                #if next point in path has a smaller distance than L2, assign that point instead and print information
                if temp < self.cells[n_cell].internal_parameters["L2"]: 

                    #assign point
                    self.cells[n_cell].internal_parameters["pp_id"] = check_id 

                    #check number of loops to change LED power
                    self.smart_loop(n_cell)

                    #print information
                    print("[CELL {0}] new direction id:".format(self.current_cell), check_id, "L2=", self.cells[n_cell].internal_parameters["L2"])
                    print("[CELL {0}] centroid:".format(self.current_cell), self.cells[n_cell].internal_parameters["centroid"], "direction:", self.cells[n_cell].internal_parameters["path"][self.cells[n_cell].internal_parameters["pp_id"]])

                #assign the value of the path at index pp_id to the direction
                self.cells[n_cell].controlled_parameters["direction"] = self.cells[n_cell].internal_parameters["path"][self.cells[n_cell].internal_parameters["pp_id"]]

            #turn around
            if self.cells[n_cell].changedirection:
                returning = False
                if cells_ready>1:
                    self.cells[n_cell].direction*= 2*(n_cell not in collision)-1
                    if n_cell in collision:
                        print('changed direction cell {0}! direction: {1}'.format(n_cell,self.cells[n_cell].direction))
            else:
                returning = (n_cell in collision)

            #get new modulator image based on the path and the shape. if path_set is off, the image is empty
            cell_image = self.controlled_parameters["path_set"]*self.create_directed_pattern(self.controlled_parameters["shape"],n_cell,returning)
            
            #list of masks for wavegradients
            if self.IlluminationType[n_cell] == 'wavegradient':

                if n_cell ==  self.IlluminationType.index('wavegradient'):
                    ResetMasks = True
                else :
                    ResetMasks = False

                cell_image = cell_image*0
                #rings follow the same gate as every other pattern: nothing before "Begin controller".
                #Without this they were drawn from the not-yet-settled segmentation right after a cell
                #was selected (a transient blob), and projected by the wave cycle during selection.
                if self.controlled_parameters["path_set"]:
                    newMasks = [m.copy() for m in self.controller.listOfMasks]
                else:
                    newMasks = [np.zeros_like(m) for m in self.controller.listOfMasks]
                if ResetMasks:
                    self.listOfMasks = newMasks
                else:
                    for i in range(len(newMasks)):
                        self.listOfMasks[i] += newMasks[i]
                
                if self.listOfMasks != []:
                    WUI = [255*ndimage.binary_erosion(msk,iterations=5) for msk in self.listOfMasks]
                    self.wavesModUI = np.sum(np.array(WUI),axis=0)
                    #GUI-only view of the rings. The eroded overlay above erases rings thinner than ~10 px,
                    #i.e. every ring of a realistic cell, so the display uses the full rings with alternating
                    #band intensities to keep neighbours distinguishable. Hardware patterns are unaffected.
                    self.wavesDisplay = np.sum([(255 if i % 2 == 0 else 110) * (np.asarray(msk) > 0) for i, msk in enumerate(self.listOfMasks)], axis=0)
                else:
                    self.wavesModUI = []
                    self.wavesDisplay = None

            #sum mask area in pixels #XXX this is wrong, it should be processed_image_list!
            self.cells[n_cell].mask_area = self.processed_image_list[n_cell].flatten().sum()

            #assign to list
            cell_images.append(cell_image)

        #get mask in layers XXX
        #Modulator contract: uint8 in [0,255], saturating where cell patterns overlap
        self.mod_image = functions.to_modulator_uint8(np.sum(cell_images,0))
        #overlay is a LABEL image: use the presence of the pattern, not its grey level, so a
        #0-255 pattern does not swamp the segmentation layer in the GUI
        self.processed_image = np.int32(np.sum(self.processed_image_list,0)*11 + (self.mod_image>0)*7 + viewCells*3)

        #follow the cells of this position for the next time it is visited
        if self.use_positions:
            self.update_tracking_boxes()
    
    def create_directed_pattern(self, width, cell_num,reverse=0):
        '''
            Create a modulator image/pattern based on the position of the center of the cell and the closest point of the path.
            The image is a mask overlapping the area of the cell, the edge of the cell, and the sector of a circle pointing to the defined direction centered at the cell.

            Parameters
            ----------
            :param width: (positive float) angular width of the sector of the cirle

            Return
            ----------
            :return: (2D uint8 matrix) modulator image based on the direction
        '''

        #for the current segmenting cell
        #if the id_set flag is on, update segment_id based on the processed image, taking the coordinates from the controlled_parameters id, and set flag id_set off
        if self.controlled_parameters["id_set"]:

            #move to next cell!
            if not (self.current_cell==0 and len(self.setup_array)==0) and not self.cells[self.current_cell].maskReady:
                self.current_cell = (self.current_cell+1)%self.num_cells

            self.cells[self.current_cell].maskReady = True
            self.controlled_parameters["id_set"] = False
            self.controlled_parameters["path_set"] = False
            id_x, id_y= self.controlled_parameters["id"]

            if len(self.setup_array)>=self.num_cells:
                self.setup_array[self.current_cell] = [id_y-self.hh, id_x-self.wh, id_y+self.hh, id_x+self.wh]
            else:
                self.setup_array.append([id_y-self.hh, id_x-self.wh, id_y+self.hh, id_x+self.wh])

            self.model.setImage(np.int32(self.processed_image_list[0])[np.newaxis]) #XXX process image will be a list?
            self.model.setup(np.array(self.setup_array))             # box for initial frame
            self.cells[self.current_cell].internal_parameters["centroid"] = np.array(self.controlled_parameters["id"])
            print('[CELL {0}] Setting box for SAM... wait for segmentation and then left click.'.format(self.current_cell))
        
        #controller step
        self.controller.step(self.processed_image_list[cell_num],
                             (not self.controlled_parameters["id_set"] and  not self.cells[cell_num].maskReady),
                             self.cells[cell_num],
                             width,
                             self.IlluminationType[cell_num],
                            self.ringnumber,
                             reverse,
                             self.edgeWidth)
        self.cells[cell_num].internal_parameters["L2"] = self.controller.L2
        self.cells[cell_num].internal_parameters["centroid"] = self.controller.centroid

        #return new mask from controller
        return self.controller.area

    def set_parameters(self, queue_dict):
        '''
            This function takes a dictionary containing the changed parameter values.
            It assigns those to the entries in controlled parameters with the same key.
            This function is called from the main code to change parameters of the model.

            Parameters
            ----------
            :param queue_dict: (dictionary) parameetr values to change
        '''

        #iterate queue and try to change the parameter.
        for control in queue_dict:
            try:

                #get parameter to change from parameter_controls. if it exists, change the controlled_parameters' parameter and print
                #parameter_controls has as value the keys of the controlled_parameters dictionary!
                parameter = self.parameter_controls[control]
                if parameter is not None:
                    self.controlled_parameters[parameter] = queue_dict[control]
                    print(control,"event set", parameter, "to", self.controlled_parameters[parameter])
            except:
                pass

    def reset(self):
        '''
            Restart the migration loop bookkeeping when illumination is enabled after the
            free-motion period.

            The cells were free to move while the light was off, so the loop/step counters
            that drive the power schedule refer to motion that was never steered. Restarting
            them makes power_array entries count from the first illuminated step, and
            clearing pp_id forces the closest path point to be re-acquired from where each
            cell actually ended up.
        '''

        #with several positions every position's cells were free to move, not only the current one
        if self.use_positions:
            cells = [c for state in self.pos_states.values() for c in state['cells']]
        else:
            cells = list(self.cells)

        for cell in cells:
            cell.smart_loop_parameters["loop_number"] = -1
            cell.internal_parameters["pp_id"] = None
            cell.direction = 1

        print('[MIGRATION] Path tracking reset: illumination starts now.')

    def write_data(self, time='', date='',fpath=''):
        '''
            Function to export data to file.
            In this model, we do not export data every frame, so this is an empty function.
        '''

        #save file name (using legacy self.file)
        if self.file is None:
            #one set of files per position, so the cells of different positions do not mix
            tag = '_{0}'.format(self.positions[self.pos]['label']) if self.use_positions else ''
            file = []
            for i in range(len(self.cells)):
                f = r'\Acq_{0}_{1}-{2}{4}_cell{3}.csv'.format(str(date),time[11:13],time[14:16],i,tag)
                file.append(f)
                #Create header
                with open(fpath+f, 'a', newline='') as csvfile:
                    csvwriter = csv.writer(csvfile, delimiter=' ', quoting=csv.QUOTE_MINIMAL)
                    csvwriter.writerow(['Step','Loop','LED', 'Centroid_X', 'Centroid_Y','mask_area'])
            self.file = file

            if self.use_positions:
                self.pos_states[self.pos]['file'] = file
        
        for i,cell in enumerate(self.cells):
            #get data in one list (ratio, power, setpoint, and 3 coeff)
            data = [cell.internal_parameters["pp_id"], 
                    cell.smart_loop_parameters["loop_number"],
                    self.led_power,
                    cell.internal_parameters["centroid"][1], #inverted
                    cell.internal_parameters["centroid"][0],
                    cell.mask_area
                    ]

            #save in csv
            with open(fpath+self.file[i], 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile, delimiter=' ', quoting=csv.QUOTE_MINIMAL)
                csvwriter.writerow(data)

    def create_path(self):
        path = []
        for cell in self.cells:
            for coo in cell.internal_parameters["path"]:
                path.append(coo)
        return path
        # return cell.internal_parameters["path"]

    def smart_loop(self,n_cell):
        '''
            Function to check control LED power for every loop. 
            This can be extended to any functionality for every loop (e.g., start new circuit, go backwards)
        '''

        #increase loop number - we start from 0!
        if self.cells[n_cell].internal_parameters["pp_id"] == self.cells[n_cell].smart_loop_parameters["start_id"]:
            self.cells[n_cell].smart_loop_parameters["loop_number"] +=1
            print('[CELL {0}] Starting loop {1}'.format(self.current_cell,self.cells[n_cell].smart_loop_parameters["loop_number"]))

        #temps for loopsNpower iteration (power, loop, index)
        ln = self.cells[n_cell].smart_loop_parameters["loop_number"]
        li = self.cells[n_cell].internal_parameters["pp_id"] - self.cells[n_cell].smart_loop_parameters["start_id"]
        li %=len(self.cells[n_cell].internal_parameters["path"])
        print('[CELL {0}] loop {1} step {2}'.format(self.current_cell,ln,li))

        #get LED power from input
        power = []
        for item in self.smart_loop_parameters['loopsNpower']:

            #if the loop number ln and loop index li exist, append
            if (item[0]==ln) and (item[1]==li):
                power.append(item[2])
        
        #assign power - only if it is in the list
        if power and self.num_cells==1:
            self.led_power = power[0]
            print('LED power for loop {0} set to {1}'.format(self.cells[n_cell].smart_loop_parameters["loop_number"],power[0]))

    def traffic_light(self,dist=1.5, width=0.8):
        dist *=self.wh

        shp = self.processed_image_list[0].shape

        view = np.zeros(shp)
        collision = np.ones(shp)

        #get segmentation, traffic view, and overlap
        j = 0
        for i,image in enumerate(self.processed_image_list):

            #look ahead 5 steps
            if self.cells[i].internal_parameters["pp_id"] is not None:
                direction = self.cells[i].internal_parameters["path"][(self.cells[i].internal_parameters["pp_id"]+5*self.cells[i].direction)%self.cells[i].internal_parameters["path"].shape[0]]
            else:
                direction = self.cells[i].internal_parameters["path"][0]
            projection = direction - self.cells[i].internal_parameters["centroid"]
            curr_view = functions.view_mask(shp,self.cells[i].internal_parameters["centroid"], projection, width, dist)
            view += curr_view

            #get overlap of cell and view
            collision *= (image*(self.primes[j]-1)+1)*(curr_view*(self.primes[j+1]-1)+1)
            j+=2

        #get if cell is looking at other. NOTE: we are not considering a triple overlap
        pdx = np.unique(collision.flatten())
        # print('pdx',pdx)
        indexes = []
        for k in range(len(self.processed_image_list)):
            tmp = pdx%self.primes[2*k+1]==0
            # print('tmp',tmp)
            tmp[pdx==self.primes[2*k+1]]=False
            tmp[pdx%self.primes[2*k]==0]=False
            # print('tmp after 2',tmp)
            indexes.append(np.any(tmp==True))
        indexes = np.where(indexes)[0]
        # print(indexes)
        return view,indexes