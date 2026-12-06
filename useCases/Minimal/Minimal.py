###############################################################
'''                 IMPORTS                                 '''
###############################################################
import sys
import pathlib
pt = str(pathlib.Path(__file__).parents[2])
print('------------',pt)
sys.path.insert(1,pt)
#Import global variables to share between modules
from UU_SmartMicroscopy.configs import globVars as gv, functions

#Import interface
from UU_SmartMicroscopy.Interface.GUI_tkinter import mainWindow

#Import bridge to microscope
#import the CLASS from its submodule: the package __init__ does not re-export it, so
#"from ...microscopeBridge import demo" would give the module and calling it would fail
from UU_SmartMicroscopy.microscopeBridge.demo import demo as demoMicroscope

#Import model to use, i.e., smart miroscopy experiment.
#NOTE: you should define the MODEL that you want to use, and from there you import the respective CONTROLLER and SEGMENTATION
from UU_SmartMicroscopy.models.demo import demo as demoModel

#Import other libraries
import os
import threading
import datetime
import time
import tkinter
import yaml

###############################################################
'''                 THREADINGS                              '''
###############################################################

#create class for parallel analysis
class ModelThread(threading.Thread):
    def __init__(self,inputs,model,Microscope):

        #initialize a threading object
        threading.Thread.__init__(self)

        #set experiment model and microscope
        self.model = model
        self.Microscope = Microscope

        #set variables
        self.interval = inputs['time_interval_s']
        gv.hasPath = False
        gv.needsCali = False

    def run(self):
        while not gv.main_event.isSet():
            
            #add parameters from settings to model
            while not gv.parameter_queue.empty():
                self.model.set_parameters(gv.parameter_queue.get())

            if not self.Microscope.running:
                time.sleep(self.interval)

            #process image using processing function
            self.cam_image = self.Microscope.Acq_image
            self.model.process_step(self.cam_image)

            #take control decision using control function
            self.model.controller_step()
            mod = self.model.mod_image
            
            self.Microscope.modulator_dict = {"image":mod, "power": 1, "set": True}
            self.Microscope.modulator_ready = True

            #assign image, segmentation, control to GUI queue
            gv.image_ui_queue.put(functions.image_to_uint8(self.cam_image))
            gv.processed_ui_queue.put(functions.image_to_uint8(self.model.processed_image))
            gv.mod_ui_queue.put(functions.image_to_uint8(mod))


class ControlThread(threading.Thread):
    def __init__(self,inputs,Microscope):

        #initialize a threading object
        threading.Thread.__init__(self)

        #set experiment model and microscope
        self.Microscope = Microscope

        #set variables
        self.interval = inputs['time_interval_s']

    def run(self):
            while not gv.main_event.isSet():

                #get snap of data if acquisition not running
                snap = self.Microscope.live_image()
                self.Microscope.Acq_image = snap
                time.sleep(self.interval)

                #If acquisition button is pressed, run acquisition
                if gv.acq_event.isSet():
                    self.Microscope.run_acquisition()
                    gv.acq_event.clear()

if __name__ == "__main__":
    ###############################################################
    '''                 INPUTS FROM YAML                        '''
    ###############################################################

    #The launcher saves the configuration it runs as configs/saved_configs/Minimal_last.yaml.
    #When Minimal.py is started directly, without the launcher, fall back to the template.
    project_root = pathlib.Path(__file__).resolve().parents[2]
    config_path = project_root / 'configs' / 'saved_configs' / 'Minimal_last.yaml'
    if not config_path.exists():
        config_path = pathlib.Path(__file__).resolve().parent / 'inputs.yaml'
    print('Reading configuration from {}'.format(config_path))

    with open(config_path, 'r') as file:
        yaml_config = yaml.safe_load(file)

    #merge all sections into one flat dictionary, same as OutcomeDriven
    microscope_inputs = yaml_config.get('general_inputs', {}) | yaml_config.get('advanced_inputs', {})
    for key in yaml_config.keys():
        if 'functionalities' in key:
            microscope_inputs = microscope_inputs | yaml_config[key]

    #Minimal always runs the simulated microscope and the demo model, whatever the yaml selects
    print("NOTE: Minimal.py always uses the demo microscope and the demo model "
          "(configuration selects microscope='{0}', model='{1}').".format(
              microscope_inputs.get('microscope'), microscope_inputs.get('model')))

    #demo data: the configured file, or the migration example shipped with the repository.
    #Try also info/demo_data/LEXY_U2OS_mCherry_100ms.tif
    if not microscope_inputs.get('demo_path'):
        microscope_inputs['demo_path'] = str(project_root / 'info' / 'demo_data' / 'Migration_HT1080_mCherry_100ms.tif')
    if not os.path.isfile(microscope_inputs['demo_path']):
        raise FileNotFoundError(
            "Demo data not found: {0}\nSet demo_path in the launcher (advanced inputs), "
            "or leave it empty to use the example from the repository.".format(microscope_inputs['demo_path']))

    #LED state, same convention as OutcomeDriven
    microscope_inputs['led_set'] = False
    microscope_inputs['led_power'] = microscope_inputs.get('initPower', 0)

    ###############################################################
    '''                 CONNECT TO MICROSCOPE                   '''
    ###############################################################

    #Define microscope object
    Microscope = demoMicroscope(microscope_inputs)

    ###############################################################
    '''                 DEFINE GLOBAL VARIABLES                 '''
    ###############################################################

    print('Demo experiment initiated...')

    #start timer
    timer = datetime.datetime.now()

    #start demo model
    demo = demoModel()

    #get variables for calibration
    gv.microscopeInfo = [Microscope.im_width,Microscope.im_height,Microscope.mod_height,Microscope.mod_width]
    gv.inputs = microscope_inputs
    gv.menuList = demo.menu_list

    ###############################################################
    '''                 RUN EXPERIMENT                          '''
    ###############################################################

    #Start thread
    model_thread    = ModelThread(microscope_inputs,demo,Microscope)
    control_thread  = ControlThread(microscope_inputs,Microscope)
    model_thread.start()
    control_thread.start()

    #start GUI
    root   = tkinter.Tk()
    window = mainWindow(root,
                        microscope_inputs,
                        Microscope.im_height,
                        Microscope.im_width)
    root.resizable(width=0, height=0)
    root.mainloop()

    #Close threads
    gv.main_event.set()
    model_thread.join()
    control_thread.join()
    threading._shutdown()

    print('Demo experiment finished.')

    #print elapsed time
    print('Elapsed time: {}'.format(datetime.datetime.now() - timer))
