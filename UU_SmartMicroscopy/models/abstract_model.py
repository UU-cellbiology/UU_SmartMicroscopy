from abc import ABC, abstractmethod

class AbstractModel(ABC):

    def __init__(self, functionalities=None):
        self.processed_image = None
        self.mod_image = None

    @abstractmethod
    def process_step(self):
        pass

    @abstractmethod
    def controller_step(self):
        pass

    @abstractmethod
    def write_data(self):
        pass

    @abstractmethod
    def set_parameters(self, parameters):
        pass

    def reset(self):
        """
            Reset the control state of the model.

            Called once when the optogenetic illumination is enabled after the
            n_points_free_motion dark period. During that period the process runs open-loop
            with the light off, so any integrator/derivative state and any elapsed-time
            reference accumulated in the meantime is meaningless and must be discarded
            before closed-loop control starts.

            Concrete (not abstract) so models without controller state need not implement it.
        """
        pass
