#region libraries
import queue
import threading
import numpy as np
import math
from itertools import permutations
import json
from skimage import filters, feature, transform 
from scipy import ndimage
import cv2
from scipy.spatial import KDTree
from . import functions
#endregion

#region queues
'''
Create events and queues for parallel processes. 
These queues are connected to the user interface class.

Events:
    main_event          ... GUI and interface
    acq_event           ... acquisition process
    cal_event           ... calibration of modulator
Queues:
    image_control_queue ... image from camera
    acq_queue           ... acquisition parameters and modulator image
    mod_control_queue   ... modulator image
    parameter_queue     ... input parameters for feedback_model from GUI
    mod_ui_queue        ... modulator image - specifically to show in GUI
    image_ui_queue      ... image from camera - specifically to show in GUI
    processed_ui_queue  ... image of segmented cell to show in GUI
'''

#events - main, acquisition, calibration
main_event = threading.Event()
acq_event = threading.Event()
cal_event = threading.Event()

#queues - image, modulator image, parameter, id, etc.
image_control_queue = queue.LifoQueue()
mod_control_queue = queue.Queue()
parameter_queue = queue.Queue()
mod_ui_queue = queue.Queue()
image_ui_queue = queue.LifoQueue()
processed_ui_queue = queue.LifoQueue()
id_queue = queue.Queue()
#endregion

#region path from migration model
'''
The GUI has the possibility to show the path used for migration. 
This path is drawn by the model class. Here, we define two variables 
to achieve this. 
    hasPath          ... boolean to decide whether the model has or not path for migration
    modelPath        ... a list with the coordinates of each point in the path
'''
hasPath = False
modelPath = []
#endregion

#region extra shared variables
'''
....
'''
microscopeInfo = []
inputs = []
menuList = []
needsCali = False
stagePos = [0,0]
#endregion

#region calibration
def camera_transposed():
    '''
        Camera-to-modulator convention of the microscope in use: the transpose_camera flag of its
        profile (configs/microscopes.json).
        False (PEX, Micro-Manager demo): the camera image and calibration points are used as
        (row, column) and the modulator image is transposed at the end.
        True (OPTO, simulated demo): the camera image and calibration points are used as (x, y).
    '''

    profile = inputs.get('microscope_profile') if isinstance(inputs, dict) else None

    if isinstance(profile, dict) and 'transpose_camera' in profile:
        return bool(profile['transpose_camera'])

    #no profile (e.g. inputs set by hand): the convention the setups had before the profiles
    scope = inputs.get('scope_type') if isinstance(inputs, dict) else None
    return scope not in ('PEX', 'DEMO')

'''
Class including all the calibration related to camera, modulator (DMD, SLM), and their images. 
The calibration consists on activating different points on the modulator, measuring an image, and relating the XY position of each pixel in the modulator with the ones in the camera.
The position of the points is given by the cal_file_60.txt file.

With help of ChatGPT
'''
class Calibration():
    def __init__(self):
        global microscopeInfo
        #get calibration point for modulator and camera
        self.slm_points, self.cam_points = self.read_points()

        #estimate the image transformation needed to relate from modulator to camera and back, based on calibration file
        self.t_slmtocam = np.linalg.inv(transform.estimate_transform("affine", self.slm_points,self.cam_points).params)
        self.t_camtoslm = np.linalg.inv(transform.estimate_transform("affine", self.cam_points,self.slm_points).params)

        #dimensions
        self.iw = microscopeInfo[0]
        self.ih = microscopeInfo[1]
        self.mh = microscopeInfo[2]
        self.mw = microscopeInfo[3]

    def read_points(self):
        '''
            Read calibration file to obtain magnification calibration for Modulator and camera. 
            This file is a .json file working as a dictionary. 'modulator' gives the coordinates for the modulator, and 'camera' for the camera.
            Saves every line as a list nested in a list, then convert to numpy array

            Return
            ----------
            :return: (2 numpy arrays) calibration points for modulator and camera, respectively.
        '''
        # print(0)
        #try reading the file, if exists
        try:
            #open file and read json
            # print(1)
            f = open(inputs['folder_name']+'/cal_file.json')
            cali_data = json.load(f)
            f.close()
            # print(2)
            #get camera coordinates, stored as (row, column); swapped to (x, y) for transposed setups
            if not camera_transposed():
                cam_points_r = np.array(cali_data['camera'])
            else:
                cam_points_r = np.array([[x[1],x[0]] for x in cali_data['camera']])
            # print(3)
            #get modulator coordinates.
            slm_points_r = np.array(cali_data['modulator'])
            # print(4)
            #if coordinate is different from cali_file, print a warning.
            if inputs['cali_coordinates'] != cali_data['modulator']:
                print('Warning: input coordinate different from cali_file.')
            # print(5)
        #if file doesn't exist use input coordiates - or zero.
        except:
            print("No calibration file found - calibration needed")
            if inputs['cali_coordinates'] is not None:
                slm_points_r = np.array(inputs['cali_coordinates'])
            else:
                slm_points_r = np.ones((3,2))    
            cam_points_r = np.array(inputs['cali_coordinates'])
        return slm_points_r, cam_points_r

    def write_points(self):
        '''
            Write calibration file to obtain magnification calibration for Modulator and camera. 
            This file is a .json file working as a dictionary. 'modulator' gives the coordinates for the modulator, and 'camera' for the camera.
            Note: this overwrites the file
        '''

        #get global inputs
        global inputs

        #create dictonary
        cali_dic = {
            'modulator' : self.slm_points.tolist(),
            'camera' : self.cam_points.tolist()
        }

        #open file and save data
        with open(inputs['folder_name']+'/cal_file.json', 'w') as f:
            json.dump(cali_dic, f)

        #print data
        print('Modulator coordinates: {}'.format(self.cam_points))
        print('Camera coordinates: {}'.format(self.slm_points))

    def set_calibration_image(self):
        '''
            Create a calibration image based on 2D gaussian distributions centered at the calibration points. 
            After creating the image based on the calibration file, start and activate modulator device.
        '''

        #gv global variables
        global cal_event
        global mod_control_queue

        #vectorize a 2D gaussian function
        f = np.vectorize(functions.gaussian_2d,signature='(),(),(k),()->(m,n)',excluded=['0','1','sigma'])
        
        #get calibration image by summing a 2D gaussian in the third dimension
        self.slm_calibration_image = np.sum(f(self.mw,self.mh,self.slm_points,1),axis=0)
        # print(np.flip(self.slm_points,axis=1))

        #convert calibration image to uint8 and convert it to a vector
        self.slm_calibration_image = functions.image_to_uint8(self.slm_calibration_image)
        # self.slm_calibration_image = self.slm_calibration_image.flatten()

        #set parallel threading event announcing the calibration is starting, activating the modulator with the calibration image
        cal_event.set()
        mod_control_queue.put({"image":self.slm_calibration_image, "power": 1000, "set": False})
    
    def get_calibration_points(self):
        '''
            Get new calibration for camera and modulator based on new image. 
            To do this, filter image with a gaussian and find 3 peaks in the image.
        '''
        global inputs
        #gv global variables
        global image_control_queue
        global cal_event

        if inputs['microscope'] != 'demo':

            #get value from image_control_queue (wait for it) and clear thread's flag
            self.cam_calibration_image = image_control_queue.get(block=True)
            cal_event.clear()

            #filter (convolution) the image using a gaussian distribution
            self.cam_calibration_image = filters.gaussian(self.cam_calibration_image,sigma=3)

            #get position of 3 (intensity) peaks within the image
            temp_points = feature.peak_local_max(self.cam_calibration_image, num_peaks=3, exclude_border=False)

            #assign and re-arrange calibration for camera and modulator
            self.cam_points = temp_points
            self.order_points()

            #estimate the image transformation needed to relate from modulator to camera and back
            self.t_slmtocam = np.linalg.inv(transform.estimate_transform("affine", self.slm_points,self.cam_points).params)
            self.t_camtoslm = np.linalg.inv(transform.estimate_transform("affine", self.cam_points,self.slm_points).params)

            #write new calibration to file
            self.write_points()
        else:
            print('no calibration for demo microscope bridge.')

    def transform_slmtocam(self, slm_pixels):
        '''
            Transform modulator image to camera image using expected transformation. Data exported to uint8

            Parameters
            ----------
            :param slm_pixels: (uint8 2D matrix) image of modulator

            Return
            ----------
            :return: (uint8 2D matrix) image of modulator in camera dimension.
        '''

        #create image with camera dimensions and "print" modulator image on it
        cam_pixels = np.zeros((self.ih,self.iw))
        cam_pixels[:slm_pixels.shape[0],:slm_pixels.shape[1]] += slm_pixels

        #transform image to modulator dimensions
        cam_pixels = ndimage.affine_transform(cam_pixels, self.t_slmtocam)

        #normalize image with 255 and convert to uint8
        if np.max(cam_pixels)>0: 
            cam_pixels *= 255/np.max(cam_pixels)
        cam_pixels = cam_pixels.astype("uint8")

        #return image
        return cam_pixels
        
    def transform_camtoslm(self, cam_pixels, preserve_scale=False):
        '''
            Transform camera image to modulator image using expected transformation. Data exported to uint8

            Parameters
            ----------
            :param cam_pixels: (uint8 2D matrix) image of camera
            :param preserve_scale: (bool, default False) if True, keep the absolute grey levels of the
                                   pattern and only saturate them into [0,255]. Required for multi-cell
                                   illumination, where the grey level encodes each cell's power fraction:
                                   the default max-normalization would always push the brightest cell to
                                   255 regardless of what the controller asked for. Also switches the
                                   affine interpolation to nearest-neighbour so grey levels are not
                                   blended across cell boundaries.

            Return
            ----------
            :return: (uint8 2D matrix) image of camera in modulator dimension.
        '''
        #create modulator image
        transposed = camera_transposed()
        if not transposed:
            mw = self.mw
            mh = self.mh
        else:
            mh = self.mw
            mw = self.mh
            #print(cam_pixels.shape)
            cam_pixels = cam_pixels.T
        slm_pixels = np.zeros((mw,mh))
        # print(slm_pixels.shape,'cal')
        #transform camera image to modulator dimensions and "print" it on the modulator image
        #order=0 (nearest) keeps discrete power levels intact; order=1 would blend neighbouring cells
        temp_pixels = ndimage.affine_transform(cam_pixels, self.t_camtoslm,
                                               order=0 if preserve_scale else 1)
        # if inputs['scope_type'] in ('PEX','DEMO'):
        #     slm_pixels += temp_pixels[:self.mh,:self.mw]
        # else:
        if transposed:
            temp_pixels = temp_pixels.T
        slm_pixels += temp_pixels[:mw,:mh]

        if preserve_scale:
            #keep absolute power levels, only saturate into range
            slm_pixels = np.clip(slm_pixels, 0, 255)
        else:
            #normalize image with 255 and convert to uint8
            if np.max(slm_pixels)>0:
                slm_pixels *= 255/np.max(slm_pixels)
        if not transposed:
            slm_pixels = slm_pixels.T
        slm_pixels = slm_pixels.astype("uint8")

        #return image
        return slm_pixels
    
    def order_points(self):
        trans = self.cam_points
        orig = self.slm_points
        angles_origin = [[],[]]
        for perm in permutations(orig):
            ang = math.degrees(math.atan2(perm[2][1]-perm[1][1], perm[2][0]-perm[1][0]) - math.atan2(perm[0][1]-perm[1][1], perm[0][0]-perm[1][0]))
            if ang < 0:
                ang +=360
            if ang<180:
                angles_origin[0].append(perm[1])
                angles_origin[1].append(ang)

        angles_trans = [[],[]]
        for perm in permutations(trans):
            ang = math.degrees(math.atan2(perm[2][1]-perm[1][1], perm[2][0]-perm[1][0]) - math.atan2(perm[0][1]-perm[1][1], perm[0][0]-perm[1][0]))
            if ang < 0:
                ang +=360
            if ang<180:
                angles_trans[0].append(perm[1])
                angles_trans[1].append(ang)

        self.slm_points = np.array(angles_origin[0])[np.argsort(angles_origin[1])]
        self.cam_points = np.array(angles_trans[0])[np.argsort(angles_trans[1])]

        global inputs
        if not camera_transposed():
            self.cam_points = np.array([self.cam_points[0],self.cam_points[2],self.cam_points[1]])

class CalibrationPattern():
    def __init__(self):
        global microscopeInfo

        #get calibration point for modulator and camera
        self.read_points()

        #dimensions
        self.iw = microscopeInfo[0]
        self.ih = microscopeInfo[1]
        self.mh = microscopeInfo[2]
        self.mw = microscopeInfo[3]

    def read_points(self):
        '''
            Read calibration file to obtain magnification calibration for Modulator and camera. 
            This file is a .json file working as a dictionary. 'modulator' gives the coordinates for the modulator, and 'camera' for the camera.
            Saves every line as a list nested in a list, then convert to numpy array

            Return
            ----------
            :return: (2 numpy arrays) calibration points for modulator and camera, respectively.
        '''

        #try reading the file, if exists
        print('wrong')
        try:
            #open file and read json
            f = open(inputs['folder_name']+'/cal_file.json')
            H = json.load(f)
            self.H = np.array(H['H'])
            try:
                self.Hinv = np.linalg.inv(self.H)
            except:
                self.Hinv = np.ones((3,3))
            f.close()
        
        #if file doesn't exist use input coordiates - or zero.
        except:
            print("No calibration file found - calibration needed")
            self.H = np.ones((3,3))
            self.Hinv = np.ones((3,3))

    def write_points(self):
        '''
            Write calibration file to obtain magnification calibration for Modulator and camera. 
            This file is a .json file working as a dictionary. 'modulator' gives the coordinates for the modulator, and 'camera' for the camera.
            Note: this overwrites the file
        '''

        #get global inputs
        global inputs

        #save json
        with open(inputs['folder_name']+'/cal_file.json', 'w') as f:
            json.dump({'H': self.H.tolist()}, f)

        #print data
        print('Calibration Homography: {}'.format(self.H))

    def set_calibration_image(self,n=50):
        '''
            Create a calibration image based on 2D gaussian distributions centered at the calibration points. 
            After creating the image based on the calibration file, start and activate modulator device.
        '''

        #gv global variables
        global cal_event
        global mod_control_queue

        #read calibration pattern XXX it can be generated as well
        # pattern_mask = cv2.imread('calibrationPattern.png', cv2.IMREAD_GRAYSCALE)
        pattern_mask = np.zeros((self.mh,self.mw))
        x,y = np.random.randint(10,self.mh-10,n),np.random.randint(10,self.mw-10,n)
        for i in range(n):
            pattern_mask[x[i]-5:x[i]+5,y[i]-5:y[i]+5] = 255

        #convert calibration image to uint8 and convert it to a vector
        self.slm_calibration_image = functions.image_to_uint8(pattern_mask)

        #set parallel threading event announcing the calibration is starting, activating the modulator with the calibration image
        cal_event.set()
        mod_control_queue.put({"image":self.slm_calibration_image, "power": 1000, "set": True})
    
    def get_calibration_points(self,kk=6,match_thresh=0.25):
        '''
            Get new calibration for camera and modulator based on new image. 
            To do this, filter image with a gaussian and find 3 peaks in the image.
        '''
        #gv global variables
        global inputs
        global image_control_queue
        global cal_event

        if inputs['microscope'] != 'demo':

            #get value from image_control_queue (wait for it) and clear thread's flag
            self.cam_calibration_image = image_control_queue.get(block=True)
            cal_event.clear()

            #normalize images
            pattern_mask = np.float16(self.slm_calibration_image)
            camera_mask = np.float32(self.cam_calibration_image)
            pattern_mask = 255*pattern_mask/np.max(pattern_mask)
            camera_mask = 255*camera_mask/np.max(camera_mask)
            camera_mask[camera_mask==np.inf] = 255
            pattern_mask[pattern_mask==np.inf] = 255

            # Threshold to ensure binary
            _, pattern_bin = cv2.threshold(np.uint8(pattern_mask), 20, 255, cv2.THRESH_BINARY)
            _, camera_bin  = cv2.threshold(np.uint8(camera_mask), 150, 255, cv2.THRESH_BINARY)
            # import matplotlib.pyplot as plt
            # plt.figure()
            # plt.imshow(camera_mask)
            # plt.show()

            #get dots positons
            pattern_pts = functions.get_centroids(pattern_bin)
            camera_pts  = functions.get_centroids(camera_bin)
            # print('campts',camera_pts)

            #find initial homography
            matches = self.descriptor_matching(pattern_pts, camera_pts, k=kk, match_thresh=match_thresh)
            H_est, inlier_matches = self.ransac_affine_from_matches(pattern_pts, camera_pts, matches, iters=2000, tol=6.0)

            # refine with inliers using least-squares homography if you need perspective:
            if H_est is not None and len(inlier_matches) >= 4:
                src = pattern_pts[inlier_matches[:,1]].reshape(-1,1,2).astype(np.float32)
                dst = camera_pts[inlier_matches[:,0]].reshape(-1,1,2).astype(np.float32)
                H_refined, mask = cv2.findHomography(dst, src, 0)  # use all inliers (no RANSAC)

                #save H
                self.H = H_refined
                self.Hinv = np.linalg.inv(H_refined)

                #write new calibration to file
                self.write_points()

            else:
                #calibration failed
                values = input("Calibration failed. Please enter new values separated by a coma for k and match_thresh (initial: 6,0.25): ")
                values = values.split(',')
                self.get_calibration_points(kk=float(values[0]),match_thresh=float(values[1]))

        else:
            print('no calibration for demo microscope bridge.')

    def transform_slmtocam(self, slm_pixels):
        '''
            Transform modulator image to camera image using expected transformation. Data exported to uint8

            Parameters
            ----------
            :param slm_pixels: (uint8 2D matrix) image of modulator

            Return
            ----------
            :return: (uint8 2D matrix) image of modulator in camera dimension.
        '''

        cam_pixels = cv2.warpPerspective(np.uint8(slm_pixels), self.Hinv, (self.ih,self.iw))
        cam_pixels = cam_pixels.astype("uint8")

        #return image
        return cam_pixels
        
    def transform_camtoslm(self, cam_pixels, preserve_scale=False):
        '''
            Transform camera image to modulator image using expected transformation. Data exported to uint8

            Parameters
            ----------
            :param cam_pixels: (uint8 2D matrix) image of camera
            :param preserve_scale: (bool, default False) accepted for signature compatibility with
                                   Calibration.transform_camtoslm. This implementation never
                                   max-normalizes, so grey levels are preserved either way; the flag
                                   only selects nearest-neighbour interpolation.

            Return
            ----------
            :return: (uint8 2D matrix) image of camera in modulator dimension.
        '''

        # slm_pixels = cv2.warpPerspective(np.uint8(cam_pixels), self.H, (self.mh,self.mw))
        slm_pixels = cv2.warpPerspective(np.uint8(cam_pixels), self.H, (self.mw,self.mh),
                                         flags=cv2.INTER_NEAREST if preserve_scale else cv2.INTER_LINEAR)
        slm_pixels = slm_pixels.astype("uint8")
        # if  acq_event.is_set():
        #     print(self.H,self.mh,self.mw)
            # import matplotlib.pyplot as plt
            # plt.imshow(np.uint8(cam_pixels))
            # plt.figure()
            # plt.imshow(slm_pixels)
        
        #return image
        return slm_pixels
    
    def knn_local_descriptors(self,pts, k=6):
        tree = KDTree(pts)
        dists, idxs = tree.query(pts, k=k+1)   # first neighbor is self (0)
        dists = dists[:, 1:]  # remove zero self-distance

        # normalize by mean neighbor distance to get scale invariance
        mean_d = np.maximum(np.mean(dists, axis=1, keepdims=True), 1e-8)
        desc = dists / mean_d

        # sort to make descriptor rotation / permutation invariant
        desc_sorted = np.sort(desc, axis=1)
        return desc_sorted

    def descriptor_matching(self,pattern_pts, camera_pts, k=6, match_thresh=0.2):
        # print('patt',pattern_pts)
        # print('cam',camera_pts)
        desc_p = self.knn_local_descriptors(pattern_pts, k=k)
        desc_c = self.knn_local_descriptors(camera_pts,  k=k)
        tree = KDTree(desc_p)
        # print('patt',pattern_pts)
        # print('cam',camera_pts)
        # print('descp',desc_p)
        # print('descc',desc_c)
        dists, idxs = tree.query(desc_c, k=1)

        # filter by descriptor distance to reduce false matches
        mask = dists < match_thresh
        matches = np.column_stack((np.where(mask)[0], idxs[mask]))
        return matches

    def ransac_affine_from_matches(self,pattern_pts, camera_pts, matches, iters=2000, tol=6.0):

        # matches: Nx2 array (camera_index, pattern_index)
        bestH, best_inliers = None, []
        if matches.shape[0] < 3:
            return None, []
        for _ in range(iters):

            # sample min set (3 pairs) for affine/homography
            sel = np.random.choice(matches.shape[0], 3, replace=False)
            src = pattern_pts[matches[sel,1]].astype(np.float32)
            dst = camera_pts[matches[sel,0]].astype(np.float32)
            H = cv2.getAffineTransform(src, dst)  # 2x3 affine

            # convert to 3x3 for homogeneous projection test
            H33 = np.vstack([H, [0,0,1]])

            # project all src matches
            src_all = np.hstack([pattern_pts[matches[:,1]], np.ones((matches.shape[0],1))])
            proj = (H33 @ src_all.T).T[:, :2]
            dst_all = camera_pts[matches[:,0]]
            errs = np.linalg.norm(proj - dst_all, axis=1)
            inliers = np.where(errs < tol)[0]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                bestH = H33
        return bestH, matches[best_inliers] if bestH is not None else (None, [])
#endregion