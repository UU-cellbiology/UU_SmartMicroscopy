#region Prelude

#region Description
'''
XXX

Language:       Python
Author(s):      Alfredo Rates and Josiah Passmore
Creation date:  2024-01-08
Contact:        a.ratessoriano@uu.nl
Git:            https://github.com/passm003/PEXscope
Version:        1.0
'''
#endregion

#region libraries
from pycromanager import Core
import numpy as np
import numpy as np
import time
import copy
import threading
from pycromanager import Acquisition, multi_d_acquisition_events
import datetime
import warnings
from ..configs import globVars as gv
from ..configs import scope_devices
from ..configs import microscopes                                   # microscope profiles (microscopes.json)
from .abstract_bridge import abstract_Bridge
#endregion

#endregion 

#region Micro-Manager bridge
class micromanager(abstract_Bridge):
    def __init__(self,inputs):
        '''
            XXX

            Structural parameters:
                self.im_height
                self.im_width
                self.mod_height
                self.mod_width
                self.mod_height
                self.mod_width
                self.acq_path
                self.acq_name
                self.running
                self.image_ready
                self.Acq_image
                self.modulator_dict
                self.modulator_ready

            Structural methods:
                self.live_image
                self.shutdown
                self.run_acquisition
                self.set_modulation

            Everything that differs between setups (Micro-Manager group and device names,
            start-up properties, focus devices) comes from the microscope profile in
            configs/microscopes.json, which the use case puts in inputs['microscope_profile'].

            Parameters
            ----------
            :param inputs: dictonary with all user inputs.
        '''

        #inherit shared bridge state (start_illumination, snaps_to_take, busy)
        super().__init__()

        #microscope profile: checked before connecting, so a mistake in microscopes.json is
        #reported before anything is sent to the hardware
        self.microscope = inputs.get('scope_type', '')
        self.profile = inputs.get('microscope_profile')
        if self.profile is None:
            #started without the use case resolving the launcher choice: look it up by key
            self.profile = microscopes.get_profile(self.microscope)
            if self.profile is None:
                raise ValueError("Unknown microscope profile '{0}'. Available: {1} ({2}).".format(
                    self.microscope, ", ".join(microscopes.load_profiles()), microscopes.PROFILES_FILE))
        microscopes.validate_micromanager(self.microscope, self.profile)
        print('Microscope: {0} (profile {1})'.format(self.profile.get('name', self.microscope), self.microscope))
        if self.profile.get('mm_config_file'):
            print('Micro-Manager should have loaded: {0}'.format(self.profile['mm_config_file']))

        #initialize Modulator
        self.core = Core()
        self.Modulator = self.core.get_slm_device()
        self.mod_height, self.mod_width = self.core.get_slm_height(self.Modulator), self.core.get_slm_width(self.Modulator)
        self.im_height, self.im_width = self.core.get_image_height(), self.core.get_image_width()

        self.Zdev = self.core.get_focus_device()
        self.XYdev = self.core.get_xy_stage_device()

        x = self.core.get_x_position(self.XYdev)
        y = self.core.get_y_position(self.XYdev)
        z = self.core.get_position(self.Zdev)
        gv.stagePos = [x,y,z]

        self.interval = inputs['time_interval_s']

        #print Modulator type
        # print('Modulator initialized, model: {}'.format(self.core.get_device_type(self.Modulator)))

        #iterate to get channels info
        channel_lab_text = ''
        channel_exp_text = ''
        for channels in inputs['channels']:
            channel_exp_text += '{},'.format(channels[1])
            channel_lab_text += '"{}",'.format(channels[0])

        self.busy = False

        #Cycle illumination for multiple positions.
        #NOTE: only multi-position models (AutomaticPath with use_positions) publish
        #gv.positions; models that never publish it simply never take the cycling path.
        self.numCycles = 1
        if 'inCycles' in inputs.keys():
            self.activationCycles = inputs['inCycles']
            if self.activationCycles:
                self.Cycle_length = inputs['Cycle_length']
                self.Cycle_pulseWidth = inputs['Cycle_pulseWidth']
                self.ehd = inputs['expectedHardwareDelay']
        else:
            self.activationCycles = False

        #free-motion gating (see abstract_Bridge.update_illumination_gate)
        self.start_illumination = False
        self.snaps_to_take = inputs.get('n_points_free_motion', 0)
        #index of the time point currently being acquired, used to drive the gate exactly once
        #per time point instead of once per acquired image
        self._current_time_index = -1

        #get path and name to save data
        self.acq_path = inputs['folder_name']
        self.acq_name = inputs['file_name']
        self.channels = inputs['channels']
        self.waiting_multichannel = inputs['waiting_multichannel']
        self.mm_power = 0
        # self.mm_power = 0

        #number of time points combined (max projection) into the image the model segments.
        #This belongs to the MODEL: only a model with an n_averages attribute asks for it (none
        #in this release, so it stays 1). The use case sets nav once the model exists.
        self.nav = 1
        self.nPos = 1

        #z-stack configuration. use_zstack is explicit: z_start==0 is a legal absolute
        #position, so it must not double as "no z-stack".
        self.use_zstack = inputs.get('use_zstack', inputs['z_start'] != 0)
        self.z_mode = inputs.get('z_mode', 'absolute')
        self.z_device = inputs.get('z_device', '')
        self.z_device_names = inputs.get('z_device_names', {})
        self.z_start, self.z_end, self.z_step = inputs['z_start'], inputs['z_end'], inputs['z_step']

        #'auto' keeps the order chosen in mm_create_MDA; 'tcpz'/'tpcz' force one
        self.acquisition_order = inputs.get('acquisition_order', 'auto')

        #resolve the logical z device into this setup's Micro-Manager label
        self.focus_device = scope_devices.resolve_focus_device(self.microscope, self.z_device, self.z_device_names)

        #create acquisition settings string
        self.mm_create_MDA(inputs['n_time_points'],inputs['time_interval_s'],channel_lab_text[:-1],channel_exp_text[:-1],inputs['z_start'],inputs['z_end'],inputs['z_step'])
        self.og_z = [inputs['z_start'],inputs['z_end'],inputs['z_step']]
        # self.mm_create_MDA(inputs['n_time_points'],inputs['time_interval_s'],channel_lab_text[:-1],channel_exp_text[:-1])

        #z-slices are accumulated per (position, channel): sharing one bucket across channels
        #makes the projection depend on acquisition order
        self.Zimages = {}
        self.posVisitCount = {}
        if self.use_zstack and self.z_step:
            self.num_z_steps  = np.ceil((inputs['z_end']-inputs['z_start'])/inputs['z_step'])+1
        else:
            self.num_z_steps = 1

        #acquisition variables
        self.led_power = inputs['led_power']
        self.led_set = inputs['led_set']
        self.running = False
        self.image_ready = False
        self.modulator_ready = False
        self.hookWait = False
        self.acq_check = True

        #Illumination bookkeeping shared by the hooks, acq_process and the activation cycles.
        #The engine and the bridge both move the stage, and images reach python after the engine
        #has moved on, so every illumination decision is taken against the position the
        #HARDWARE is at, not the position of the image being processed.
        self.pos_masks = {}          #position index -> latest pattern of that position (+power, version)
        self._mask_version = 0
        self._slm_shown = None       #(position, version) currently on the modulator
        self._slm_lock = threading.Lock()
        #the hooks (engine thread) and acq_process (image thread) both decide 'the stage is at
        #position p, so switch the LED / load p's pattern'. Each decision and its action must be
        #one step, or the LED of a position the stage just left is switched on at the next one.
        self._illum_lock = threading.RLock()
        self._hw_pos = None          #position index the stage is at (engine or cycles)
        self._engine_pos = None      #position index of the last event the engine executed
        self._engine_xyz = {}        #x/y/z the engine last set - its own idea of where the stage is
        self._cycles_done_t = -1     #last time point whose activation cycles have finished

        #recovery from lost snaps (see run_acquisition): how many restarts in a row may fail without
        #acquiring any new image before the experiment is ended, plus the bookkeeping needed to resume
        self.max_snap_retries = inputs.get('max_snap_retries', 3)
        self._run_t0 = None             #wall-clock time of the first event of the run
        self._last_hook_axes = None     #axes of the event about to be acquired
        self._last_processed_t = -1     #highest time index that reached acq_process
        self._images_processed = 0      #images that reached acq_process, to detect progress

        #diagnostic switch: keep the modulator idle during acquisitions (segmentation still runs)
        self.skip_modulator_upload = inputs.get('skip_modulator_upload', False)

        #internal queue variables
        self.modulator_dict = {"image":np.zeros((self.im_height,self.im_width)), "power": self.led_power, "set": self.led_set}
        self.Acq_image = np.zeros((self.im_height,self.im_width))

        #initialization
        self.mm_init()
        self.prev_channel = self.mm_get_channel()

        self.pauseLED = inputs.get('pause_led',True)

    def live_image(self):
        self.core.snap_image()
        tagged_image = self.core.get_tagged_image()

        x = self.core.get_x_position(self.XYdev)
        y = self.core.get_y_position(self.XYdev)
        if x//10 != gv.stagePos[0]//10 or y//10 != gv.stagePos[1]//10: #XXX keeping XY position!
            self.set_position(gv.stagePos[0:2])

        return np.reshape(tagged_image.pix, newshape=[tagged_image.tags['Height'], tagged_image.tags['Width']])

    def shutdown(self):
        self.mm_led(False)
        self.core.set_slm_image(self.Modulator,np.zeros((self.mod_height,self.mod_width)).astype("uint8").flatten())
        self.core.display_slm_image(self.Modulator)
        self.mm_led(False)
        # self.core.set_slm_image(self.Modulator,np.zeros((self.mod_height,self.mod_width)).astype("uint8").flatten())
        # self.core.display_slm_image(self.Modulator)

    def set_modulation(self,mask=''):
        if self.skip_modulator_upload and self.running:
            #diagnostic run: the model still computes patterns, but nothing reaches the modulator
            return
        if type(mask)==type(''):
            self.core.set_slm_image(self.Modulator,self.modulator_dict["image"])
            self.core.display_slm_image(self.Modulator)
            # self.core.set_slm_image(self.Modulator,self.modulator_dict["image"])
            # self.core.display_slm_image(self.Modulator)
        else:
            # import matplotlib.pyplot as plt
            # plt.imshow(mask)
            # plt.show()
            mask = mask.flatten()
            self.core.set_slm_image(self.Modulator,mask)
            self.core.display_slm_image(self.Modulator)
            # self.core.set_slm_image(self.Modulator,mask)
            # self.core.display_slm_image(self.Modulator)

    def run_acquisition(self):
        '''
        Run the acquisition procedure. This function takes all the acquisiton processes defined and communicate to micromanager.
        This function depends on acq_process and mod_hook as linked functiosn to multi_d_acquisition_events().

        If the camera loses a snap ("Snap Image Failure", error 25 of the Andor sCMOS adapter), the
        experiment is resumed instead of ended. The camera keeps working after such a failure, so a
        new Acquisition is started with the events that were not acquired yet (see remaining_events).
        Every restart writes a new dataset folder (micromanager appends _1, _2, ...); time indices
        are kept, so the datasets can be merged afterwards. Other errors still end the experiment.
        '''

        if hasattr(gv, 'positions'):
            #the position list carries its own focus device; it wins over the configured one
            #because the stored z values are only meaningful for that device. OutcomeDriven
            #refuses to start if the two disagree, so reaching this point means they match.
            if getattr(gv, 'focusDevice', ''):
                self.mm_setFocusDevice(gv.focusDevice)

            #With xyz_positions, micromanager treats z_start/z_end as OFFSETS around each
            #position's own z - a z-stack is then always relative. So:
            #  relative z (or no stack) -> keep the per-position z and pass the offsets as written
            #  absolute z               -> drop the per-position z and send xy only, so the one
            #                              absolute z range stands for every position
            absolute_stack = self.use_zstack and self.z_mode != 'relative'

            if len(gv.positions[0]) == 3 and not absolute_stack:
                #pycromanager refuses both position keys at once
                self.acq_args.pop("xy_positions", None)
                self.acq_args["xyz_positions"] = gv.positions
                if self.use_zstack:
                    #the raw values are the offsets; the absolute range resolve_z_range computed
                    #would otherwise be added on top of each position's z
                    self.acq_args["z_start"] = self.og_z[0]
                    self.acq_args["z_end"] = self.og_z[1]
            else:
                self.acq_args.pop("xyz_positions", None)
                self.acq_args["xy_positions"] = [pos[:2] for pos in gv.positions]

            self.nPos = len(gv.positions)
        else:
            #single position: apply the focus device chosen in the launcher
            self.mm_setFocusDevice(self.focus_device)

        self.posImages = [[np.zeros((self.im_height,self.im_width)) for r in range(self.nav)] for p in range(self.nPos)]

        #reset per-run accumulators so a second acquisition does not inherit stale state
        self.Zimages = {}
        self.posVisitCount = {}
        self._current_time_index = -1
        self.pos_masks = {}
        self._slm_shown = None
        self._hw_pos = None
        self._engine_pos = None
        self._engine_xyz = {}
        self._cycles_done_t = -1

        #bookkeeping used to resume after a lost snap
        self._run_t0 = None
        self._last_hook_axes = None
        self._last_processed_t = -1
        self._images_processed = 0

        events = self.build_events()

        #set flag as true
        self.running = True

        failures_without_progress = 0
        try:
            while events:
                processed_before = self._images_processed
                try:
                    self.acquire_events(events)
                    break
                except Exception as e:
                    if 'Snap Image Failure' not in str(e):
                        raise

                    #count only failures with no new image since the previous (re)start, so a camera
                    #that really stopped working still ends the experiment
                    if self._images_processed == processed_before:
                        failures_without_progress += 1
                    else:
                        failures_without_progress = 1
                    if failures_without_progress > self.max_snap_retries:
                        raise

                    events = self.remaining_events(events)

                    #the last image of the time point before the resume may never have reached
                    #acq_process, so its activation cycles will not run: do not let the hooks
                    #wait for them
                    if events:
                        self._cycles_done_t = max(self._cycles_done_t,
                                                  int(events[0]['axes'].get('time', 0)) - 1)
                    message = ('Snap Image Failure at {0}. Resuming from time point {1} ({2} events left, attempt {3}/{4}).'
                               .format(self._last_hook_axes, events[0]['axes'].get('time') if events else '-',
                                       len(events), failures_without_progress, self.max_snap_retries))
                    warnings.warn(message)
                    try:
                        self.core.log_message('FeedbackMicroscopy: ' + message)
                    except Exception:
                        pass

                    if not events or not self.wait_before_resume(events):
                        break
        finally:
            #set flag as False
            self.running = False

    def build_events(self):
        '''
        Create the full list of acquisition events for this run, including the per-position start
        times of multi-position runs and the number of activation cycles.

        Return
        ----------
        :return: (list of dictionaries) pycromanager acquisition events
        '''

        events = multi_d_acquisition_events(**(self.acq_args))

        #a z-stack is complete after as many slices as the events contain; computing it from
        #(z_end - z_start)/z_step can disagree with pycromanager's own rounding, and a stack
        #that is never 'complete' never feeds the model (nor releases the activation cycles)
        z_values = {e['axes']['z'] for e in events if 'z' in e.get('axes', {})}
        self.num_z_steps = max(1, len(z_values))

        if hasattr(gv, 'positions') and not self.activationCycles:
            #spread the positions over the interval, one slot each. The start time comes from each
            #event's OWN time and position, not from its index in the list: by index it assumed a
            #position occupies channels x z_slices consecutive events, which only holds for the
            #position-major order and fell apart once a z-stack was added.
            for e in events:
                ax = e.get('axes', {})
                e['min_start_time'] = (ax.get('time', 0) * self.interval
                                       + (self.interval / self.nPos) * ax.get('position', 0))
        elif hasattr(gv, 'positions') and self.activationCycles:
            self.numCycles = int(self.interval/max(self.Cycle_length,self.nPos*(self.Cycle_pulseWidth+2*self.ehd))) # XXX I am calculate 2*ehd as we will first take pictures then activate
            #at least one pass, otherwise the cycling loop would silently do nothing
            self.numCycles = max(self.numCycles, 1)
            if self.numCycles<=1:
                warnings.warn('ERROR! With this setup, you will have one or less cycles per time point!')
            else:
                print('With this setup, you will have {} cycles per time point'.format(self.numCycles))

        return events

    def acquire_events(self, events):
        '''
        Acquire a list of events in one pycromanager Acquisition.

        pycromanager times min_start_time from the first snap of each Acquisition, so the events are
        rebased on the first one: a resumed acquisition keeps the original spacing between events.

        Parameters
        ----------
        :param events: (list of dictionaries) acquisition events, in acquisition order
        '''

        t_first = events[0].get('min_start_time')
        batch = copy.deepcopy(events)
        if t_first is not None:
            for e in batch:
                if 'min_start_time' in e:
                    e['min_start_time'] = e['min_start_time'] - t_first

        #start acquisition event with defined arguments. the image process function is acq_process and the hardware hook is mod_hook
        with Acquisition(directory=str(self.acq_path),
                         name=str(datetime.date.today())+self.acq_name,
                         show_display=True,
                         image_process_fn=self.acq_process,
                         pre_hardware_hook_fn=self.mod_hook,
                         post_hardware_hook_fn=self.post_hardware_hook) as acq:
            acq.acquire(batch)

    def remaining_events(self, events):
        '''
        Events still to acquire after a lost snap.

        The time point of the failed event is repeated only if none of its images reached acq_process.
        Otherwise the model would be fed that time point twice (e.g. a PID controller stepping twice),
        so the acquisition continues with the next time point.

        Parameters
        ----------
        :param events: (list of dictionaries) events of the acquisition that failed

        Return
        ----------
        :return: (list of dictionaries) events from the resume time point onwards
        '''

        failed_t = None
        if self._last_hook_axes is not None:
            failed_t = self._last_hook_axes.get('time')
        if failed_t is None:
            failed_t = self._last_processed_t + 1

        resume_t = failed_t if self._last_processed_t < failed_t else failed_t + 1
        return [e for e in events if e.get('axes', {}).get('time', 0) >= resume_t]

    def wait_before_resume(self, events):
        '''
        Let the failed acquisition finish its last image, then wait until the first remaining event
        is due according to the original schedule.

        Parameters
        ----------
        :param events: (list of dictionaries) events that will be acquired next

        Return
        ----------
        :return: (bool) False if the user closed the program while waiting
        '''

        #acq_process of the last image may still be waiting for the model and uploading a pattern
        deadline = time.time() + 120
        while self.hookWait and time.time() < deadline:
            time.sleep(0.1)
        if self.hookWait:
            warnings.warn('acq_process still busy after 120 s; resuming anyway.')
            self.hookWait = False

        t_first = events[0].get('min_start_time')
        if self._run_t0 is not None and t_first is not None:
            while time.time() < self._run_t0 + t_first:
                if gv.main_event.is_set():
                    return False
                time.sleep(max(0, min(0.5, self._run_t0 + t_first - time.time())))

        return not gv.main_event.is_set()

    def acq_process(self,image,metadata):
        '''
        This function is called every time we take a new picture with Acquisition. 
        Here, the image is collected along with the modulator image and saved together, along with their metadata.
        The output of this function is saved automatically. 

        Parameters
        ----------
        :param image: return file from the Acquisition function from pycromanager, i.e., acquire image.
        :param metadata: return file from the Acquisition function from pycromanager, i.e., metadata of the acquire image.

        Return
        ----------
        :return: (list with 2 tuples) Each tuple consist of image+metadata. they correspond to camera image and modulator image, respectively
        '''


        #if the flag acq_check is on (only when an object of the class is created), get acquisition channel from metadata and set flag off
        self.hookWait=True
        ax = metadata['Axes']

        if self.acq_check:
            self.acq_channel1 = self.event_channel(metadata, ax)
            self.acq_check = False

        pos_idx   = int(ax.get('position', 0))
        chan      = self.event_channel(metadata, ax)
        t_idx     = int(ax.get('time', 0))

        #tells run_acquisition whether a failed time point already fed the model
        self._last_processed_t = max(self._last_processed_t, t_idx)
        self._images_processed += 1

        #free-motion gating, evaluated ONCE PER TIME POINT.
        #Counting acquired images instead would expire the dark period almost immediately,
        #because one time point yields (channels x z-slices x positions) images.
        if t_idx != self._current_time_index:
            self._current_time_index = t_idx
            self.update_illumination_gate(t_idx)

        #accumulate z-slices per (position, channel) so channels cannot mix in one projection
        key = (pos_idx, chan)
        self.Zimages.setdefault(key, []).append(image)
        zstack_ready = len(self.Zimages[key]) >= self.num_z_steps

        if not zstack_ready:
            #wait until this (position, channel) stack is complete before doing anything
            self.hookWait=False
            return [(image, metadata)]

        z_projection = np.max(np.stack(self.Zimages[key], axis=2), axis=2)
        self.Zimages[key] = []

        #store the projection of the control channel for this position.
        #This must happen for EVERY position and regardless of how many channels are
        #configured; restricting it to single-channel runs left posImages all zeros and
        #the model segmenting a black frame.
        if chan == self.acq_channel1:
            nav_idx = self.posVisitCount.get(pos_idx, 0) % self.nav
            self.posImages[pos_idx][nav_idx] = z_projection
            self.posVisitCount[pos_idx] = self.posVisitCount.get(pos_idx, 0) + 1

        #a time point is complete for this position once its LAST channel has been acquired
        timepoint_complete = (chan == self.last_channel_name())
        last_position = (pos_idx >= self.nPos - 1)

        #inCycles only applies to multi-position models (by design). For any model that does not
        #publish positions it must be ignored - treating it as 'on' used to skip BOTH paths, so the
        #model was never fed during acquisition and the LED was never driven.
        cycling = self.cycling()

        if cycling and timepoint_complete and last_position:
            #visit every position several times within one imaging interval
            self.run_activation_cycles(t_idx)

        elif not cycling:
            #feed the model with this position and pick up the pattern it produces
            if chan == self.acq_channel1:
                #tell the model which position this image is from. Reading the stage here would
                #be wrong whenever the engine has already moved on to the next position.
                self.image_stage_position(pos_idx)
                self.Acq_image = np.max(self.posImages[pos_idx],0)
                self.image_ready = True

                while not self.modulator_ready:
                    time.sleep(0.1)
                self.store_mask(pos_idx, self.modulator_dict)
                self.modulator_ready = False

                #project it now only if the stage is still at this position; otherwise mod_hook
                #loads it when the engine comes back here
                with self._illum_lock:
                    if self._hw_pos == pos_idx:
                        self.show_position(pos_idx)

            #illuminate between images, once the whole time point is imaged (so the light is not
            #pulsed between z-slices) - and only if the stage has not left this position yet
            if timepoint_complete:
                with self._illum_lock:
                    entry = self.pos_masks.get(pos_idx)
                    if entry is not None and self._hw_pos == pos_idx:
                        self.apply_led(entry['power'], entry['set'])

        self.hookWait=False

        return [(image, metadata)]

    def cycling(self):
        '''
        Whether this run illuminates the positions in activation cycles (inCycles). Multi-position
        only, by design: a model that publishes no positions never cycles.

        Return
        ----------
        :return: (bool)
        '''

        return bool(self.activationCycles) and hasattr(gv, 'positions')

    def image_stage_position(self, pos_idx):
        '''
        Publish the stage coordinates an image was taken at, for the models that pick the cells
        of a position from gv.stagePos (AutomaticPath with positions).

        They come from the position list, not from the stage: images reach acq_process after the
        engine has moved on, and reading the stage then attributed the image to the NEXT position.

        Parameters
        ----------
        :param pos_idx: (int) position index of the image

        Return
        ----------
        :return: (list) [x, y, z]
        '''

        if hasattr(gv, 'positions') and 0 <= pos_idx < len(gv.positions):
            pos = [float(v) for v in gv.positions[pos_idx]]
            if len(pos) < 3:
                pos.append(gv.stagePos[2] if len(gv.stagePos) > 2 else 0.0)
            gv.stagePos = pos
            return pos

        #single position: the stage has not moved
        return self.get_position()

    def store_mask(self, pos_idx, modulator_dict):
        '''
        Keep the latest pattern the model made for a position, with the LED power it asked for.

        Parameters
        ----------
        :param pos_idx: (int) position index
        :param modulator_dict: (dictionary) image, power and set from the model thread
        '''

        self._mask_version += 1
        self.pos_masks[pos_idx] = {'image': modulator_dict['image'],
                                   'power': modulator_dict['power'],
                                   'set': modulator_dict['set'],
                                   'version': self._mask_version}

    def show_position(self, pos_idx):
        '''
        Put the latest pattern of a position on the modulator, unless it is already there.

        Parameters
        ----------
        :param pos_idx: (int) position index

        Return
        ----------
        :return: (bool) True if that position's pattern is on the modulator
        '''

        entry = self.pos_masks.get(pos_idx)
        if entry is None:
            return False

        with self._slm_lock:
            if self._slm_shown != (pos_idx, entry['version']):
                #Microscope.busy also guards the modulator against the GUI threads
                while self.busy:
                    time.sleep(0.02)
                self.busy = True
                try:
                    self.set_modulation(entry['image'])
                finally:
                    self.busy = False
                self._slm_shown = (pos_idx, entry['version'])

        return True

    def hardware_position(self):
        '''
        Index of the position the stage is at (None before the first event).

        Return
        ----------
        :return: (int or None)
        '''

        return self._hw_pos

    def event_channel(self, metadata, ax):
        '''
        Return the channel IDENTITY of an acquisition event.

        Channels are identified by NAME throughout micromanager metadata. The cycling branch
        used to compare metadata['Axes']['channel'] against an integer index, which never
        matched, so that branch never executed.

        Parameters
        ----------
        :param metadata: (dictionary) metadata of the acquired image
        :param ax: (dictionary) metadata['Axes']

        Return
        ----------
        :return: (string) channel name
        '''

        #the event's own label first: metadata['Channel'] is only the current preset of the
        #Core channel group, which is 'Default' (or another group's preset) whenever that
        #group is not the acquisition's channel group - and then every image looked like the
        #same channel
        if ax.get('channel') not in (None, ''):
            return str(ax['channel'])

        if 'Channel' in metadata and metadata['Channel'] is not None:
            return str(metadata['Channel'])

        return ''

    def last_channel_name(self):
        '''
        Name of the channel acquired last within a time point.

        Return
        ----------
        :return: (string) name of the last configured channel
        '''

        if not self.channels:
            return ''

        return str(self.channels[-1][0])

    def apply_led(self, power=None, enable=None):
        '''
        Single point where the optogenetic LED is driven.

        Every power/enable change goes through here so the free-motion gate cannot be
        bypassed. Previously the gate was applied in one place and then immediately undone
        by an ungated mm_set_power/mm_led pair a few lines later.

        Parameters
        ----------
        :param power: (number) LED power requested by the controller
        :param enable: (bool) whether the LED should be on
        '''

        if not self.start_illumination:
            #still inside the free-motion period: keep the light off
            power, enable = 0, False

        if power != None:
            self.mm_set_power(power)
            self.led_power = power

        if enable != None:
            self.mm_led(bool(enable))
            self.led_set = bool(enable)

    def run_activation_cycles(self, t_idx=None):
        '''
        Visit every position repeatedly within a single imaging interval, illuminating each
        one for Cycle_pulseWidth seconds.

        This is the alternative to splitting the interval into one long illumination per
        position, and is selected with the inCycles option. It is a multi-position feature and
        is only reached by models that publish gv.positions.

        Every position gets the same light: the LED is off while the stage travels, the pattern
        of the position is loaded and the stage has arrived before the LED goes on, and every
        pass visits all positions. The bridge moves the stage behind the acquisition engine's
        back, so afterwards the stage is returned to where the engine left it (the engine only
        moves a stage when an event asks for a DIFFERENT value than it set last), and the next
        time point is released only once the cycles are over (see mod_hook).

        Parameters
        ----------
        :param t_idx: (int) time point the cycles belong to
        '''

        deadline = None
        if t_idx is not None and self._run_t0 is not None:
            deadline = self._run_t0 + (t_idx + 1) * self.interval

        try:
            for cycle in range(self.numCycles):
                t00 = time.time()

                for p,pos in enumerate(gv.positions):
                    t0 = time.time()

                    #LED off before the stage moves
                    self.apply_led(0, False)
                    self.set_position(pos)
                    self._hw_pos = p

                    #segment this position's image of the current time point
                    self.Acq_image = np.max(self.posImages[p],0)
                    self.image_ready = True
                    while not self.modulator_ready:
                        time.sleep(0.1)
                    self.store_mask(p, self.modulator_dict)
                    self.modulator_ready = False

                    #its own pattern, and only once the stage has arrived
                    self.show_position(p)
                    self.wait_for_stage()
                    print('applying led...')
                    self.apply_led(self.pos_masks[p]['power'], True)

                    wasted = (time.time()-t0)
                    print('Hardware changes took {} seconds'.format(wasted))
                    time.sleep(self.Cycle_pulseWidth)

                self.apply_led(0, False)

                #passes start Cycle_length apart. Nothing follows the last pass, so waiting after
                #it would only delay the next time point.
                if cycle < self.numCycles - 1:
                    cycleWait = time.time()-t00
                    print('Waiting for {} s...'.format(self.Cycle_length-cycleWait))
                    time.sleep(max(0,self.Cycle_length-cycleWait))
        finally:
            self.apply_led(0, False)
            self.restore_engine_state()
            if t_idx is not None:
                self._cycles_done_t = max(self._cycles_done_t, t_idx)

        if deadline is not None and time.time() > deadline + 1:
            warnings.warn('Activation cycles of time point {0} ended {1:.0f} s after the next time point '
                          'was due: {2} passes of {3} positions do not fit in time_interval_s next to the '
                          'imaging. The time lapse runs late; shorten Cycle_length/Cycle_pulseWidth or '
                          'lengthen the interval.'.format(t_idx, time.time() - deadline, self.numCycles,
                                                         len(gv.positions)))

    def wait_for_stage(self):
        '''
        Block until the XY stage and the focus drive have arrived.
        '''

        try:
            self.core.wait_for_device(self.XYdev)
            if self.Zdev:
                self.core.wait_for_device(self.Zdev)
        except Exception as e:
            warnings.warn('Could not wait for the stage ({}).'.format(e))

    def restore_engine_state(self):
        '''
        Return the stage to where the acquisition engine last put it.

        The engine skips a stage move when an event asks for the value it set last, so a stage
        the bridge moved and left elsewhere was imaged at the wrong place: after the activation
        cycles, the first z-slices of the next time point were taken at the LAST position while
        labelled as the first one.
        '''

        xyz = self._engine_xyz
        if 'x' in xyz and 'y' in xyz:
            pos = [xyz['x'], xyz['y']]
            if 'z' in xyz:
                pos.append(xyz['z'])
            self.set_position(pos)
            self.wait_for_stage()
        self._hw_pos = self._engine_pos

    def wait_for_cycles(self, t_prev):
        '''
        Hold the acquisition engine until the activation cycles of time point t_prev are over.

        Waiting for hookWait alone is not enough: an image reaches python after the engine has
        moved on, so the hook of the next time point could pass before the cycles had started -
        and then the engine and the cycles moved the stage at the same time.

        Parameters
        ----------
        :param t_prev: (int) time point whose cycles must have finished
        '''

        limit = time.time() + max(120, 3 * self.interval)
        while self._cycles_done_t < t_prev and not gv.main_event.is_set():
            if time.time() > limit:
                warnings.warn('Activation cycles of time point {} did not finish; continuing the '
                              'acquisition.'.format(t_prev))
                self._cycles_done_t = t_prev
                break
            time.sleep(0.05)

    def mod_hook(self, event):
        '''
        Runs before the engine sets the hardware for an event (stage, channel, z).

        - with activation cycles, holds the next time point until the cycles are over
        - switches the LED off before the stage leaves a position, and before every image when
          pause_led is set
        - loads the pattern of the position the stage is going to, so the modulator never
          shows another position's pattern there

        Parameters
        ----------
        :param event: output from Aquisiton function from pycomanager.

        Return
        ----------
        :return: same input, event.
        '''

        events = event if isinstance(event, list) else [event]
        ax = events[0].get('axes', {})

        #remember the event about to be acquired: if its snap fails, run_acquisition resumes from it
        self._last_hook_axes = dict(ax)
        if self._run_t0 is None:
            self._run_t0 = time.time()

        while self.hookWait:
            time.sleep(0.1)

        t = int(ax.get('time', 0))
        if self.cycling() and t > 0:
            self.wait_for_cycles(t - 1)

        p = int(ax.get('position', 0))

        with self._illum_lock:
            moving = (p != self._hw_pos)
            #announce the move before anything else, so acq_process stops illuminating the
            #position the stage is leaving
            self._hw_pos = p
            self._engine_pos = p

            if self.pauseLED or moving:
                if self.pauseLED:
                    print('LED off via hook')
                self.apply_led(enable=False)

            if moving:
                self.show_position(p)

        for e in events:
            self._engine_xyz.update({k: e[k] for k in ('x', 'y', 'z') if k in e})

        #return input
        return event

    def post_hardware_hook(self,event):
        '''
        Runs once the engine has set the hardware (stage arrived, channel set), right before the
        image. With pause_led off, the optogenetic light is switched on here during imaging -
        with the pattern of the position actually under the objective. Then waits for the
        channel to settle.
        '''

        first = event[0] if isinstance(event, list) else event
        p = int(first.get('axes', {}).get('position', 0))

        if not self.pauseLED and self.start_illumination:
            with self._illum_lock:
                entry = self.pos_masks.get(p)
                if entry is not None and self._hw_pos == p and self.show_position(p):
                    if (entry['power'], bool(entry['set'])) != (self.led_power, bool(self.led_set)):
                        self.apply_led(entry['power'], entry['set'])

        if len(self.channels)>1:
            time.sleep(self.waiting_multichannel)
        return event

    # def set_LED(self,power=None,set=None):
    #     '''
    #     Set power to LED 
    #     XXX
    #     '''

    #     #set LED status
    #     if set is not None:
    #         if set:
    #             print("change set ON")
    #             time.sleep(0.1)
    #             self.mm_led(True)
    #             time.sleep(0.5)
    #         else:
    #             print("change set OFF")
    #             time.sleep(0.1)
    #             self.mm_led(False)
    #             time.sleep(0.5)

    #     #set LED power
    #     if power is not None:
    #         print("change power")
    #         time.sleep(0.1)
    #         self.mm_set_power(power)
    #         time.sleep(0.5)

    def set_channel(self,channel='1-Transmission',previous=False):
        '''
        Change filter wheel - for now only for calibration
        XXX
        '''

        if previous:
            
            try:
                time.sleep(0.1)
                # tmp = self.mm_get_channel()
                tmp = self.mm_get_channel()
                time.sleep(0.5)
                self.mm_channel(self.prev_channel)
                # self.mm_channel(self.prev_channel)
                time.sleep(1)
                self.prev_channel = tmp
            except:
                print('Change of channel failed')
        else:
            try:
                time.sleep(0.1)
                self.prev_channel = self.mm_get_channel()
                # self.prev_channel = self.mm_get_channel()
                time.sleep(0.5)
                self.mm_channel(channel)
                # self.mm_channel(channel)
                time.sleep(1)
            except:
                print('Change of channel failed')

    def set_position(self,pos,Zdev='',XYdev=''):
        if Zdev=='':
            Zdev = self.Zdev
        if XYdev=='':
            XYdev = self.XYdev

        self.core.set_xy_position(XYdev,pos[0],pos[1])
        if len(pos)>=3:
            self.core.set_position(Zdev,pos[2])
            gv.stagePos = pos
        else:
            gv.stagePos[0:2] = pos

    def get_position(self,Zdev='',XYdev=''):
        if Zdev=='':
            Zdev = self.Zdev
        if XYdev=='':
            XYdev = self.XYdev

        x = self.core.get_x_position(XYdev)
        y = self.core.get_y_position(XYdev)
        z = self.core.get_position(Zdev)
        gv.stagePos = [x,y,z]
        return [x,y,z]

    def mm_channel(self,channel=''):
        '''
        The functions mm_ depend on the configuration file and hardware used in the micromanager software. 
        '''
        #the channels are presets of the profile's channel_group (configs/microscopes.json)
        self.core.set_config(self.profile['channel_group'], channel)

    def mm_set_power(self,val):
        '''
        Set the optogenetic LED power on the profile's led_power device property.
        '''
        dev = self.profile.get('led_power')
        if dev:
            self.core.set_property(dev['device'], dev['property'], val)
        elif self.profile.get('simulated') and val != self.mm_power:
            #no device holds the LED power (e.g. the Micro-Manager demo), so it is only reported
            print('[{0}] LED power set to {1}'.format(self.microscope, val))
        self.mm_power = val

    def mm_led(self,set):
        '''
        Switch the optogenetic LED as the profile's led_switch says: with the on/off presets of
        a configuration group, or by writing the power (0 = off) to the led_power property.
        '''
        switch = self.profile.get('led_switch')
        if switch == 'power':
            dev = self.profile['led_power']
            self.core.set_property(dev['device'], dev['property'], self.mm_power if set else 0)
        elif switch:
            self.core.set_config(switch['group'], switch['on'] if set else switch['off'])

        if self.profile.get('simulated'):
            #report transitions only: mod_hook switches the LED off before every image
            if bool(set) != getattr(self, '_demo_led_on', None):
                self._demo_led_on = bool(set)
                print('[{0}] LED {1} (power {2})'.format(self.microscope, 'ON' if set else 'OFF', self.mm_power))

    def mm_get_channel(self):
        '''
        Current imaging channel: the profile's channel_readout property, or else the current
        preset of its channel_group.
        '''
        readout = self.profile.get('channel_readout')
        if readout:
            return self.core.get_property(readout['device'], readout['property'])
        return self.core.get_current_config(self.profile['channel_group'])
            
    def mm_create_MDA(self,points,interv,chan,exp,z_start,z_end,z_step):
        '''
        The functions mm_ depend on the configuration file and hardware used in the micromanager software.

        The z-stack is built from three user choices:
            use_zstack  ... whether a stack is acquired at all (z_start==0 is a valid
                            absolute position, so it cannot double as "no stack")
            z_device    ... which focus device drives it (stepper zdrive or piezo/pfs offset),
                            applied through the Core-Focus property at acquisition time
            z_mode      ... whether z_start/z_end are absolute stage coordinates or offsets
                            relative to the current focus position
        '''
        #the channels are presets of the profile's channel_group
        acq_settings = r'"num_time_points":{0},"time_interval_s":{1},"channel_group": "{4}","channels":[{2}],"channel_exposures_ms":[{3}]'.format(points,interv,chan,exp,self.profile['channel_group'])

        if self.use_zstack:
            zs, ze = self.resolve_z_range(z_start, z_end)
            acq_settings += r',"z_start":{0},"z_end":{1},"z_step": {2}'.format(zs,ze,z_step)

        self.acq_args = '{'+acq_settings+'}'
        self.acq_args = eval(self.acq_args)
        if self.activationCycles:
            #channel outermost: the filter moves once per channel sweep. Cycling images the whole
            #time point first and visits the positions afterwards, so it needs no per-position block
            self.acq_args["order"] = "tcpz"
        else:
            #position outermost: each position is acquired as ONE block (all its channels and
            #z-slices), which the one-visit-per-interval schedule of build_events needs
            self.acq_args["order"] = "tpcz"

        #the yaml may force one of the two orders
        if self.acquisition_order in ("tcpz", "tpcz"):
            self.acq_args["order"] = self.acquisition_order

    def resolve_z_range(self, z_start, z_end):
        '''
        Turn the configured z range into the absolute values micromanager expects.

        Parameters
        ----------
        :param z_start: (float) start of the stack, absolute or relative depending on z_mode
        :param z_end: (float) end of the stack, absolute or relative depending on z_mode

        Return
        ----------
        :return: (tuple of floats) absolute z_start, z_end

        NOTE: in 'relative' mode the offsets are resolved once, against the focus position
        at the time the acquisition settings are built. For a MULTI-POSITION acquisition each
        position carries its own z, so verify on the setup whether micromanager re-centres the
        stack per position before relying on relative mode there.
        '''

        if self.z_mode != 'relative':
            return z_start, z_end

        try:
            #offsets are taken around the device that will actually drive the stack
            dev = self.focus_device if self.focus_device else self.Zdev
            z_now = self.core.get_position(dev)
        except Exception as e:
            warnings.warn('Could not read current focus position for relative z-stack ({0}). '
                          'Falling back to absolute values.'.format(e))
            return z_start, z_end

        print('Relative z-stack around {0:.2f} um: [{1:.2f}, {2:.2f}]'.format(z_now, z_now+z_start, z_now+z_end))
        return z_now + z_start, z_now + z_end

    def mm_init(self):
        '''
        Set the profile's startup_properties once, e.g. OPTO: Mosaic3 PixelMode = 256Grays.
        '''
        for item in self.profile.get('startup_properties') or []:
            self.core.set_property(item['device'], item['property'], item['value'])

    def mm_setFocusDevice(self,dev):
        '''
        Point the Micro-Manager Core at the focus device that should drive the z-stack.

        "Core"-"Focus" is a standard Micro-Manager property, not a scope-specific one, so this
        is applied for every setup. It used to be restricted to OPTO, which silently left PEX
        z-stacks on whatever device happened to be selected.

        Parameters
        ----------
        :param dev: (string) Micro-Manager device label. Empty string leaves Core-Focus untouched.
        '''

        if not dev:
            return

        try:
            self.core.set_property("Core", "Focus", dev)
            self.Zdev = dev
            print('Focus device set to {}'.format(dev))
        except Exception as e:
            warnings.warn('Could not set focus device to "{0}" ({1}). '
                          'Keeping the device currently selected in Micro-Manager.'.format(dev, e))
#endregion