"""Abstract classes for Library bridge between Python and microscope software."""

from abc import ABC, abstractmethod


class abstract_Bridge(ABC):

    def __init__(self):
        self.im_height = None
        self.im_width = None
        self.dmd_height = None
        self.dmd_width = None
        self.acq_path = None
        self.acq_name = None
        self.running = None
        self.image_ready = None
        self.Aq_image = None
        self.modulator_dict = None
        self.modulator_ready = None

        #free-motion gating: optogenetic illumination stays off for the first
        #snaps_to_take time points, then start_illumination latches True.
        #Declared here so every bridge exposes them - the use case reads
        #Microscope.start_illumination on every model iteration.
        self.start_illumination = False
        self.snaps_to_take = 0

        #cooperative lock shared with the use-case threads
        self.busy = False

    def update_illumination_gate(self, time_index):
        """
            Latch start_illumination once the free-motion period has elapsed.

            Parameters
            ----------
            :param time_index: (int) 0-based index of the CURRENT TIME POINT. Must be a time
                               index, not a running image count: with multiple channels,
                               z-slices or positions there are many images per time point.

            Return
            ----------
            :return: (bool) True on the transition only, so the caller can reset controllers once.
        """
        if self.start_illumination:
            return False

        if time_index >= self.snaps_to_take:
            self.start_illumination = True
            print('Free motion finished ({0} time points): optogenetic illumination ENABLED.'.format(self.snaps_to_take))
            return True

        print('Free motion: no optogenetic light yet (time point {0}/{1})'.format(time_index + 1, self.snaps_to_take))
        return False


    @abstractmethod
    def live_image(self): 
        pass

    @abstractmethod
    def set_modulation(self): 
        pass

    @abstractmethod
    def run_acquisition(self): 
        pass
    
    @abstractmethod
    def shutdown(self): 
        pass


    
