#region Prelude
#region Description
''' DESCRIPTION
Main program with user interface to acquire images with PEX microscope using feedback loop control. 
In this main program, we use user interfaces to connect to the microscope via micromanager. 
Three threads are used to simultaneusly have a window, the control loop, and the model loop.

Language:       Python
Author(s):      Jakob Schröder, Josiah Passmore, Alfredo Rates and Ihor Smal
Creation date:  2023-06-19
Contact:        a.ratessoriano@uu.nl
Git:            https://github.com/UU-cellbiology/FeedbackMicroscopy
Version:        4.0

'''
#endregion
#region Libraries
import sys
import pathlib
pt = pathlib.Path(__file__).parents[2]
sys.path.insert(1,str(pt))                                                              # sys.path entries must be str; Path objects are silently ignored
import tkinter                                                                          #GUI library
import time                                                                             # Time measurements
import datetime                                                                         # Time (and date) measurements
import threading                                                                        # Paralelize process
from skimage import filters, feature, transform                                         # Image analysis library
import os                                                                               # System handling
from pathlib import Path                                                                # Get and manage directories object-oriented
import importlib                                                                        # Necessary to initialize classes andmodels from strings 
import json                                                                             # Nice formatting for files like metadata and calibration
import numpy as np
import tifffile
import yaml
from pycromanager import Dataset
import math
from UU_SmartMicroscopy.configs import functions                                # Tailored-made functions
from UU_SmartMicroscopy.Interface.GUI_tkinter import mainWindow
from UU_SmartMicroscopy import models                                                        # Package/folde that keeps all the Models as separate classes in separate files 
from UU_SmartMicroscopy.configs import globVars as gv                                                           #shared variables with other modules
from UU_SmartMicroscopy.configs import define_lexy_setpoints
from UU_SmartMicroscopy.configs import scope_devices                            # logical z device -> micromanager label
from UU_SmartMicroscopy.configs import microscopes                              # microscope profiles (microscopes.json)
#endregion
#endregion

#region Setting up
#region basic user input

'''
Basic inputs from user read from a yaml file.
The launcher saves the configuration it runs as configs/saved_configs/OutcomeDriven_last.yaml.
Without it (e.g. a fresh clone run without the launcher), use the template of this use case.
'''

config_path = pt.joinpath("configs/saved_configs/OutcomeDriven_last.yaml")
if not config_path.exists():
    config_path = pt.joinpath("useCases/OutcomeDriven/inputs.yaml")
with open(config_path, "r") as file:
    yaml_config = yaml.safe_load(file)

#merge dictonary
inputs = yaml_config["general_inputs"] | yaml_config["advanced_inputs"]
inp_k = list(yaml_config.keys())
inp_k = [k for k in inp_k if 'functionalities' in k]
for key in inp_k:
    inputs = inputs | yaml_config[key]

#attenuation is a string... XXX
inputs['attenuation'] = float(inputs['attenuation'])

#a relative folder_name is resolved against the repository folder, not the working directory
if not os.path.isabs(inputs['folder_name']):
    inputs['folder_name'] = str(pt.joinpath(inputs['folder_name']))
#endregion

#region other user input
'''
Extra inputs are present in a second dictonary. Both dictonaries will merge. 
Additionally, create metadata file.
'''

#add time to PID coeff and extra variables
inputs["functionalities"] = inputs.copy()
inputs['functionalities']["pid_config"]['PID_coef'].append(inputs['time_interval_s'])
# inputs['functionalities']['PID_coef'].append(inputs['time_interval_s'])
inputs['functionalities']['file_name'] = inputs['file_name']
inputs['functionalities']['fluorescence_excitation_intensity'] = inputs['coolLED']
inputs['functionalities']['exposure_time'] = inputs['channels'][0][-1]
inputs['functionalities']['init_power'] = inputs['initPower']
inputs['led_set'] = False
inputs['led_power'] = inputs['initPower']
inputs['dt'] = 1700

num_cells = inputs["num_cells"]
#NOTE: n_points_free_motion is consumed by the microscope bridge (snaps_to_take), which is
#what actually gates the LED. It used to be copied into an unused local here, which made it
#look implemented while doing nothing.


if inputs["functionalities"]["setpoint_name"] != "custom":
    # If name is custom, use the defined setpoint array, otherwise overwrite
    inputs["functionalities"]["setpoint_array"] = getattr(define_lexy_setpoints, inputs["functionalities"]["setpoint_name"])(num_cells, inputs["n_time_points"])
    # print(inputs["functionalities"]["setpoint_array"], len(inputs["functionalities"]["setpoint_array"][0]))


#Microscope profile (configs/microscopes.json). The launcher choice, e.g. micromanager_PEX,
#names the bridge module (micromanager) and the profile (PEX) holding the settings that differ
#between setups: Micro-Manager group and device names, focus devices, camera orientation and
#LED calibration. The bridge, the calibration and the models read them from the profile.
bridge_name, scope_key, microscope_profile = microscopes.resolve(inputs['microscope'])
inputs['microscope'] = bridge_name
inputs['scope_type'] = scope_key
inputs['microscope_profile'] = microscope_profile
inputs['functionalities']['scope_type'] = scope_key
inputs['functionalities']['microscope_profile'] = microscope_profile

#get demo file streaming if needed
if inputs['microscope']=='demo' and inputs['demo_path']=='':
    #resolved against the repository root, so it does not depend on the working directory
    if inputs['model']=='LEXY_SAM':
        inputs['demo_path'] = str(pt.joinpath('info/demo_data/LEXY_U2OS_mCherry_100ms.tif'))
    else:
        inputs['demo_path'] = str(pt.joinpath('info/demo_data/Migration_HT1080_mCherry_100ms.tif'))

#create metadata file name NOTE: the metadata will only be saved in a succesful run!
# nameFile_metadata = '_{0}_{1}-{2}'.format(str(datetime.date.today()),time.ctime()[11:13],time.ctime()[14:16])
nameFile_metadata = ''
dateNow = str(datetime.date.today())
#endregion

#region Hardware setup
'''
Initialize microscope object: the bridge module of the selected microscope profile.
Available bridges: micromanager (one profile per setup in configs/microscopes.json) and demo.
'''

#define Microscope object
microscope_module = importlib.import_module('UU_SmartMicroscopy.microscopeBridge.{}'.format(inputs['microscope']))
class_ = getattr(microscope_module, inputs['microscope'])
Microscope = class_(inputs)

#get model object from text extracted from pop-up window
#The third element called functionalities is a dictionary with possible additional functions. Mandatory for modularity. 
models_module = importlib.import_module('UU_SmartMicroscopy.models.{}'.format(inputs['model']))
class_ = getattr(models_module, inputs['model'])
model = class_(Microscope.im_height, Microscope.im_width, functionalities = inputs["functionalities"])

#Only a model that asks for it (attribute n_averages) combines several time points into the
#image it segments; none of the models in this release does, so nav stays 1. The bridge is created before the model, so tell it here.
if hasattr(Microscope, 'nav'):
    Microscope.nav = getattr(model, 'n_averages', 1)

#region z device consistency
'''
Multi-position models read their stage coordinates from a position list, which also records
WHICH focus device those z values belong to (z drive or piezo / pfs offset). The z-stack
configured in the launcher assumes a device too. If the two disagree, the stack would be
driven with coordinates that mean nothing for the selected device, so stop here rather than
ruining the experiment.
'''

if hasattr(gv, 'focusDevice') and gv.focusDevice and inputs.get('use_zstack', False):

    configured = scope_devices.resolve_focus_device(inputs['scope_type'],
                                                    inputs.get('z_device', ''),
                                                    inputs.get('z_device_names', {}))

    if configured and configured != gv.focusDevice:
        raise SystemExit(
            "\n*** Z DEVICE CONFLICT - experiment not started ***\n"
            "The launcher is configured for {0},\n"
            "but the position list was saved with focus device '{1}'.\n"
            "The z-stack values are only meaningful for the device they were recorded with.\n"
            "Fix this by either:\n"
            "  - setting z_device in the launcher to the device of the position list, or\n"
            "  - rebuilding the position list with the device you want to use.\n".format(
                scope_devices.describe_focus_device(inputs['scope_type'],
                                                    inputs.get('z_device', ''),
                                                    inputs.get('z_device_names', {})),
                gv.focusDevice))

    if not configured:
        print("NOTE: no z device configured in the launcher; using '{0}' from the position "
              "list.".format(gv.focusDevice))
#endregion

#get variables for calibration
gv.microscopeInfo = [Microscope.im_width,Microscope.im_height,Microscope.mod_height,Microscope.mod_width]
gv.inputs = inputs
gv.menuList = model.menu_list
gv.needsCali = True
inputs['run'] = False
#endregion

#region Folder and Hash
'''
Make sure folder exists and store Git hash
'''

#make sure saving path exists
if not os.path.exists(inputs['folder_name']):
    os.makedirs(inputs['folder_name'])

#get Git hash and store it in inputs dictonary
#NOTE: this will only work if the code is used from a git clone (and git is installed)!
try:
    import subprocess
    inputs['git'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(pt), capture_output=True,
                                   text=True, timeout=10).stdout.strip()
except Exception:
    inputs['git'] = ''

#endregion
#endregion

#region Threads
'''
Define the two classes for parallel processing. 
One is for modeling (i.e., process images and get modulator image) and the other is for controlling (i.e., control microscope and start acquisition). 
'''
class ModelThread(threading.Thread):
    def __init__(self):

        #initialize a threading object
        threading.Thread.__init__(self)

        #set experiment model from feedback_model
        self.model = model

        #set path, if possible
        if hasattr(self.model, 'create_path'):
            gv.hasPath = True
            gv.modelPath = self.model.create_path()
        else:
            gv.hasPath = False

        self.mask_addition = 0
        self.mask_addition = 0

        self.maskIdx = 0

        #tracks the free-motion gate so the model is reset exactly once, on the transition
        self.was_illuminating = False

        #start timer
        self.timer = time.time()

    def run(self):
        '''
        Run the adquisition and control loop.
        Acquire image, process the image, compute the new modulator patern.
        The procedure is based on the functions from feedback_model
        '''

        #run as long as the main event is off - Window still open
        while not gv.main_event.is_set():

            start_illumination = Microscope.start_illumination

            #the free-motion period just ended: discard the control state accumulated while
            #the light was forced off, otherwise the first closed-loop command reflects an
            #error the controller was never allowed to act on
            if start_illumination and not self.was_illuminating:
                self.was_illuminating = True
                try:
                    self.model.reset()
                except Exception as e:
                    print('Could not reset the model at the end of free motion: {}'.format(e))

            #image acquisition - if image is available
            if gv.acq_event.is_set() and Microscope.image_ready:

                #get image
                self.cam_image = Microscope.Acq_image
                Microscope.image_ready = False

                #process image using processing function from feedback_model to segment cell
                self.model.process_step(self.cam_image)

                #add image to GUI queue as uint8
                gv.image_ui_queue.put(functions.image_to_uint8(self.cam_image))
                    
                #get new modulator image based on the control model
                self.model.controller_step()

                #add segmented cell to queue as uint8
                gv.processed_ui_queue.put(functions.image_to_uint8(self.model.processed_image))

                #export segmented cell
                #save mask in separated file
                global nameFile_metadata
                if nameFile_metadata=='':
                    #Micro-Manager writes the dataset into folder_name/<date><file_name>_<n>: reuse that name.
                    #The demo bridge writes no dataset folder, so fall back to a time-stamped name.
                    tmp_folders = [f for f in os.listdir(inputs['folder_name']) if dateNow+inputs['file_name'] in f and os.path.isdir(inputs['folder_name']+'/'+f) and f[-1]!='i']
                    if tmp_folders:
                        nameFile_metadata = tmp_folders[np.argmax([f.split('_')[-1] for f in tmp_folders])]
                    else:
                        nameFile_metadata = dateNow+inputs['file_name']+time.strftime('_%H-%M')
                try:
                    fname = inputs['folder_name']+'/'+nameFile_metadata+'_mask_'+str(self.mask_addition)+'.tiff'
                    tifffile.imwrite(fname, self.model.processed_image.astype("uint8"), append=True)
                    if os.path.getsize(fname)>=4294967296:
                        self.mask_addition+=1
                except:
                    print('Error while saving mask file.')

                #set modulator image to the queue. If the model has control over intensity, assign this as well
                if hasattr(self.model, 'led_power'):
                    self.queue_mod_image(self.model.mod_image, self.model.led_power, set=True)
                else:
                    self.queue_mod_image(self.model.mod_image, set=True)

                #set flag on
                Microscope.modulator_ready = True

                #save data using feedback_model function
                self.model.write_data(time.ctime(), datetime.date.today(),inputs['folder_name'])

            elif not gv.acq_event.is_set() and not gv.image_control_queue.empty():

                #get image
                self.cam_image = gv.image_control_queue.get()

                if  gv.cal_event.is_set():
                    gv.image_control_queue.put(self.cam_image)

                #process image using processing function from feedback_model to segment cell
                self.model.process_step(self.cam_image)

                #add image to GUI queue as uint8
                gv.image_ui_queue.put(functions.image_to_uint8(self.cam_image))

                #add segmented cell to queue as uint8
                gv.processed_ui_queue.put(functions.image_to_uint8(self.model.processed_image))

                #control loop - if no modulator image is available
                if gv.mod_control_queue.empty():
                    
                    #get new modulator image based on the control model
                    self.model.controller_step()

                    #set modulator image to the queue. If the model has control over intensity, assign this as well
                    if hasattr(self.model, 'led_power'):
                        self.queue_mod_image(self.model.mod_image, self.model.led_power)
                    else:
                        self.queue_mod_image(self.model.mod_image)
                
                    #if not acquiring, try closing saving file
                    try:
                        if self.model.file is not None:
                            self.model.file.close()
                            self.model.file = None
                    except: pass 

            #add parameters from settings to feedback_model
            while not gv.parameter_queue.empty():
                self.model.set_parameters(gv.parameter_queue.get())
   
            if gv.acq_event.is_set() and hasattr(self.model, 'IlluminationType') and ('wavegradient' in self.model.IlluminationType) :

                    #XXX needs to be moved upwards
                    timer = 5
                    masks = getattr(self.model, 'listOfMasks', [])

                    #get new elapsed time
                    elapsed = time.time() - self.timer #s?
                    #with several positions, animate only while the stage is at the position
                    #the model's rings belong to; otherwise another position's pattern would be
                    #projected there
                    if elapsed>timer and len(masks) > 0 and not self.at_model_position():
                        self.timer = time.time()

                    elif elapsed>timer and len(masks) > 0:
                        self.timer = time.time()
                        print('---wave')
                        # import matplotlib.pyplot as plt
                        # plt.imshow(masks[self.maskIdx])
                        # plt.show()
                        # print('========set modulator from main')
                        while Microscope.busy:
                            time.sleep(0.1)
                        Microscope.busy = True
                        time.sleep(0.1)
                        #rings and pattern are both already in modulator units, so combine and
                        #saturate them rather than renormalizing; gate on the free-motion flag
                        print('========',np.max(masks[self.maskIdx]))
                        wave_pattern = functions.to_modulator_uint8(masks[self.maskIdx]*255 + self.model.mod_image)
                        #show the ring that is actually being projected (dark during free motion); this cycle
                        #used to reach only the modulator, so it could never be seen in the GUI
                        gv.mod_ui_queue.put(functions.to_modulator_uint8(wave_pattern * start_illumination))
                        wave_pattern = calibration.transform_camtoslm(wave_pattern, preserve_scale=True)
                        Microscope.set_modulation(functions.to_modulator_uint8(wave_pattern * start_illumination))
                        Microscope.busy = False
                        self.maskIdx += 1
                        self.maskIdx %= len(masks)

    def at_model_position(self):
        '''
        Whether the stage is at the position whose cells the model currently holds. Always True
        for single-position runs, or when the bridge does not report its position.
        '''

        if not getattr(self.model, 'use_positions', False):
            return True
        hw = getattr(Microscope, 'hardware_position', lambda: None)()
        labels = list(getattr(self.model, 'positions', {}))
        if hw is None or getattr(self.model, 'pos', None) not in labels:
            return True
        return labels.index(self.model.pos) == hw

    def queue_mod_image(self,mod_image, power=None, set=None):
        '''
        Convert Modulator image to uint8 and assign to corresponding queues

        Parameters
        ----------
        :param mod_image: (2D matrix uint8) original image from modulator
        :param power: (positive int) power related to the image to save in queue
        :param set: (boolean) set flag related to the image to save in queue
        '''
        
        #get global inputs
        global inputs

        #if no power or set available, set from global
        if power is None:
            power = inputs['led_power']
        if set is None:
            set = inputs['led_set']

        #Models already emit the modulator contract: uint8 in [0,255], where 255 means the
        #full LED power currently set and lower values scale it down per cell.
        #image_to_uint8 must NOT be used here: it rescales the brightest pixel to 255, which
        #silently discarded the per-cell power encoding and made the brightest cell saturate
        #on every frame regardless of what the controller asked for.
        if hasattr(self.model, 'IlluminationType') and 'wavegradient' in self.model.IlluminationType:
            try:
                mod_image = functions.to_modulator_uint8(mod_image+self.model.wavesModUI)
            except:
                mod_image = functions.to_modulator_uint8(mod_image)
        else:
            mod_image = functions.to_modulator_uint8(mod_image)
        #GUI: draw the rings as visible bands (see AutomaticPath.wavesDisplay). Only the display
        #changes; mod_image, which is transformed and sent to the modulator below, is untouched.
        ui_image = mod_image
        waves_display = getattr(self.model, 'wavesDisplay', None)
        if isinstance(waves_display, np.ndarray) and waves_display.shape == mod_image.shape:
            ui_image = functions.to_modulator_uint8(np.maximum(mod_image, waves_display))
        gv.mod_ui_queue.put(ui_image)

        #calibrate image - preserve_scale keeps the grey levels through the affine transform
        mod_image_cal = calibration.transform_camtoslm(mod_image, preserve_scale=True) # quick fix

        #if calibration is not running, save parameters (image, power, set value) to queue
        if not gv.cal_event.is_set(): 

            if gv.acq_event.is_set(): 
                Microscope.modulator_dict = {"image":mod_image_cal, "power": power, "set": set, "image_ui": mod_image}
                # import matplotlib.pyplot as plt
                # plt.imshow(mod_image_cal)
                # plt.figure()
                # plt.imshow(mod_image)
                # plt.show()

            gv.mod_control_queue.put({"image":mod_image_cal, "power": power, "set": set})

class ControlThread(threading.Thread):
    def __init__(self):
        
        #initialize a threading object
        threading.Thread.__init__(self)

        #start timer
        self.timer = time.time()

        #assign flag and channel name
        self.acq_check = True
        self.acq_channel1 = "asdf"
    
    def run(self):
        '''
        Get modulator image and assign it to the modulator and to queue. 
        '''
        
        #run as long as the main event is off, i.e., window still open
        while not gv.main_event.is_set():
            
            #run as long as the main event AND acquisition event is off
            while not gv.main_event.is_set() and not gv.acq_event.is_set():
                
                #get live image and add to queue
                gv.image_control_queue.put(self.snap_from_core())

                #if modulator queue is not empty, get and assign modulator image. 
                if not gv.mod_control_queue.empty():

                    #get and set image
                    modulator_dict = gv.mod_control_queue.get()
                    while Microscope.busy:
                        time.sleep(0.1)
                    Microscope.busy = True
                    #already calibrated and in modulator units: saturate, do not renormalize
                    Microscope.set_modulation(functions.to_modulator_uint8(modulator_dict["image"]))
                    Microscope.busy = False

                #calculate and assign elapsed time
                time.sleep(0.001*(inputs['dt'] - int(1000*time.time()) % inputs['dt']))
                elapsed = time.time() - self.timer
                self.timer = time.time()

            #if we go out of the loop because the acquisition event is on, run the run_acquisition function
            if not gv.main_event.is_set():
                
                self.run_acquisition()
    
    def snap_from_core(self):
        '''
        Get image from core and reshape it. This communicates with pycromanager.

        Return
        ----------
        :return: (2D matrix uint8) reshaped image from core
        '''
        
        #acquire live image
        while Microscope.busy:
            time.sleep(0.1)
        Microscope.busy = True
        tagged_image = Microscope.live_image()
        Microscope.busy = False
        
        #return reshaped image
        return tagged_image

    def run_acquisition(self):
        '''
        XXX
        '''

        # if True: #only if model allows for plotting?
            # gv.plot_manager.start_plotter()

        while Microscope.busy:
            time.sleep(0.1)
        Microscope.run_acquisition()

        while Microscope.running:
            time.sleep(0.5)

        # clear event object and set main event
        inputs['run'] = True
        # clear event object and set main event
        inputs['run'] = True
        gv.acq_event.clear()
        gv.main_event.set()
        gv.main_event.set()

#endregion 

#region Actual execution
'''Modulator coordinates: [[719 361]
 [215 870]
 [154 361]]
Camera coordinates: [[250 500]
 [350 400]
 [360 500]]
Run program using the functions and GUI previously defined. 
We base our code in threads. there are three threads, one for calibration, other for control, and other for model. 
'''
#Start threads
calibration    = gv.Calibration()
# calibration    = gv.CalibrationPattern()
control_thread = ControlThread()
model_thread   = ModelThread()

control_thread.start()
model_thread.start()

#start GUI
root   = tkinter.Tk()
window = mainWindow(root,inputs,Microscope.im_height, Microscope.im_width)
root.resizable(width=0, height=0)
root.mainloop()

#Close threads
gv.main_event.set()
model_thread.join()
control_thread.join()
threading._shutdown()

#Turn LED off
Microscope.shutdown()

#Save metadata as json file
if inputs['run']:
    with open(inputs['folder_name']+'/'+nameFile_metadata+'_metadata.json', 'w') as f:
            json.dump(inputs, f)

#region Fiji export
'''
Save Fiji-friendly data: one ImageJ TIFF per position (TZCYX), with the segmentation mask as an
extra channel. Only possible after an acquisition that wrote a Micro-Manager dataset (not for the
demo microscope), and only when masks were saved.
'''

def export_fiji(pth):
    out_dir = pth.parent / f'{pth.name}_fiji'

    mask_parts, m = [], 0
    while (f := pth.parent / f'{pth.name}_mask_{m}.tiff').exists():
        with tifffile.TiffFile(f) as tif:
            mask_parts.append(np.stack([s.asarray() for s in tif.series]))
        m += 1
    if not mask_parts:
        print('Fiji export skipped: no mask files found.')
        return
    mask = np.concatenate(mask_parts, axis=0)          # (P, Y, X)

    out_dir.mkdir(exist_ok=True)
    dataset = Dataset(str(pth))
    dp = dataset.as_array()                            # dask, axes = dataset.axes order + (y, x)

    md = dataset.summary_metadata
    axes = ''.join(k[0] for k in dataset.axes.keys()) + 'yx'

    for ax in 'ptzc':
        if ax not in axes:
            dp = dp[np.newaxis]
            axes = ax + axes
    dp = dp.transpose([axes.index(a) for a in 'ptzcyx'])
    P, T, Z, C, Y, X = dp.shape

    if mask.shape[0] == (T-1)*P:
        mask_parts.append(mask[-1*P:])
        mask = np.concatenate(mask_parts)
        print('Last mask index missing..')
    elif mask.shape[0] != T*P:
        raise ValueError(f'{mask.shape[0]} mask frames, expected T*P = {T}*{P} = {T*P}')

    mask = mask.reshape(T, P, Y, X)                    # [t, p]

    # optional calibration
    px = md.get('PixelSize_um') if isinstance(md, dict) else None
    dz = md.get('z-step_um') if isinstance(md, dict) else None
    meta = {'axes': 'TZCYX', 'unit': 'um'}
    if dz: 
        meta['spacing'] = dz

    LIMIT = int(4 * 2**30 * 0.95)          # ImageJ-TIFF ~4 GiB limit, with margin for headers

    itemsize = dp.dtype.itemsize
    bytes_per_t = Z * (C + 1) * Y * X * itemsize          # +1 = mask channel
    if bytes_per_t > LIMIT:
        print('WARNING: a single timepoint exceeds 4 GB; files will be too large for ImageJ format')

    n_parts = max(1, math.ceil(T * bytes_per_t / LIMIT))
    n_parts = min(n_parts, T)
    tpp = math.ceil(T / n_parts)                          # timepoints per part (same for all parts, last may be shorter)
    n_parts = math.ceil(T / tpp)

    for p in range(P):
        for k in range(n_parts):
            t0, t1 = k * tpp, min((k + 1) * tpp, T)
            img = np.asarray(dp[p, t0:t1])                # loads only this chunk
            msk = np.broadcast_to(mask[t0:t1, p].astype(img.dtype)[:, None, None],(t1 - t0, Z, 1, Y, X))       # same mask for every z of a time frame
            out = np.concatenate([img, msk], axis=2)

            suffix = f'_part{k}' if n_parts > 1 else ''
            tifffile.imwrite(
                out_dir / f'{pth.name}_pos{p:02d}{suffix}.tif', out,
                imagej=True, metadata=meta,
                resolution=(1/px, 1/px) if px else None,
            )

#export only after an acquisition, and never let a failed export end the program with a traceback
if inputs['run'] and nameFile_metadata:
    try:
        export_fiji(pathlib.Path(inputs['folder_name']+'/'+nameFile_metadata))
    except Exception as e:
        print('Fiji export failed: {}'.format(e))
#endregion
#endregion
