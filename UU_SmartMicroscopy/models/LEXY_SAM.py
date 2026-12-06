#region Libraries
import numpy as np
import scipy, scipy.ndimage, scipy.linalg
import time
import csv
from ..configs import functions
from ..configs import microscopes
from ..Controllers.PID_controller import PIDController
from ..Controllers import MPC_controller as MPC
from ..Controllers.kalman_filter import KalmanFilter, ExtendedKalmanFilter
from .abstract_model import AbstractModel
import importlib
import copy
from skimage.measure import regionprops,moments
from typing import Optional, Dict
import control
import casadi
from pathlib import Path
import do_mpc
#endregion


def get_LEXY_model(model_config):
    kim = model_config["k_im"]; kon = model_config["k_on"]; koff = model_config["k_off"]; kp_n = model_config["kp_n"]; kp_c = model_config["kp_c"]; kex = model_config["k_ex"]
        
    A = np.array([  [-koff - kex,  kon, kim,          0],
                    [koff,        -kon, 0,          kim],
                    [kex,           0, - koff - kim, kon],
                    [0,             0, koff,       -kon - kim]])
    N = np.zeros((4,4))
    N[0,1] = kp_n
    N[1,1] = -kp_n
    N[2,3] = kp_c
    N[3,3] = -kp_c

    x0 = np.array(model_config["x_init"]).reshape((-1,1))
    x0 = scipy.linalg.expm( A * 1e5 ) @ x0
    x0 = x0 / (x0[0] + x0[1])

    return A, N, x0

class LEXYCell():
    """
        Base class for LEXY cells. This class is intended to be extended by specific cell types. This implements minimal required variables.

        Method required for subclass:
        - controller_step(): computes a desired irradiance u in mW/cm2
    """
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict],
                 model_config: Optional[Dict]):
        

        self.maskReady = False
        self.led_power = init_power
        self.mask_power = 0
        self.mask_nuc_filter = [0,0]
        self.desired_u = 0
        self.time_passed = 0.0

        self.controlled_parameters = {
            "id": np.array([0, 0]),  # position to get new id of segmented cell
            "id_set": False,  # flag to set new id of segmented cell
            "led_set": False,  # flag to set LED on
            "setpoint": 0.1,  # concentration setpoint
            "applied_irradiance": 0.0,  # last applied control value
            # "controller": PIDController(K=LEXY_parameters[0:-1],T=LEXY_parameters[-1])  # PID Controller object
        }

        # loop control: variables to change parameters (e.g. LED intensity) after certain loops
        self.smart_loop_parameters = {
            "setpoint_array": setpoint_array,  # array of tuples to change setpoint at a certain time (in seconds)
            "counter": time.time(),  # time counter
        }
        

        self.controlled_variable = controlled_variable
        self.normalization = normalization_strategy

        # internal parameters for the model
        self.internal_parameters = {
            "segment_id": [1,1],  # label/id of the segment to consider
            "nucleus": np.zeros(shape),  # mask of segmented nucleus of cell
            "cytosol": np.zeros(shape),  # mask of segmented cytosol of cell
            "minimum_int_measurement": normalization_parameters[0], # Minimum measured intensity in nucleus intensity
            "maximum_int_measurement": normalization_parameters[1], # Maximum measured intensity in nucleus intensity
            "controlled_variable": 1.0, # Variable used in feedback
            "initial_measurement": 1.0, # Initial measurement of controlled variable, used for defining setpoints
            "bg": 1.0,  # background value
            "ratio": 1,  # concentration ratio between nucleus and cytosol
            "nucleus_intensity": 1.0,  # Mean intensity measured in nucleus
            "cytosol_intensity": 1.0,  # Mean intensity measured in cytosol
            "LQR_feedforward": 0.0,        # Feedforward LQR component
            "LQR_feedback": 0.0,           # LQR feedback component
            "yhat": 1.0,                     # Kalman filter estimate of measurement
        }

    def get_setpoint(self):
        """Get setpoint at current time"""
        self.time_passed = time.time() - self.smart_loop_parameters['counter'] #XXX
        setpoint = [item[1] for item in self.smart_loop_parameters['setpoint_array'] if self.time_passed > item[0]]

        if len(setpoint)<1:
            if 'nucleus' in self.controlled_variable:
                self.controlled_parameters["setpoint"] = 1
            else:
                self.controlled_parameters["setpoint"] = 0
        else:
            self.controlled_parameters["setpoint"] = setpoint[-1]

    def reset(self):
        pass


class LEXYCell_PID(LEXYCell):
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict],
                 model_config: Optional[Dict],
                 use_gainscheduling: bool = False
                 ):
        '''
        LEXY Cell controlled by a PID controller.
        '''
        super().__init__(setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config=controller_config,
                 model_config=model_config)

        if controlled_variable == "nucleus_intensity" or controlled_variable == "ratio":
            parity = -1.0
        else:
            parity = 1.0

        # Integrator lower bound: the ratio needs more room below zero (as in the former PID_LEXY_SAM model)
        lower_bound = -0.5 if controlled_variable == "ratio" else -0.1

        # Initialize Controller
        self.controller = PIDController(
            K=controller_config["PID_coef"][:-1],
            T=controller_config["PID_coef"][-1],
            antiwindup=controller_config["use_antiwindup"],
            parity=parity,
            lb=lower_bound
        )
        
        self.controller_config = controller_config
        
        # Setup Gain scheduling if enabled
        if use_gainscheduling:
            self.controller.setup_gain_scheduling()

    def process_estimators(self):
        """Normalize the controlled variable"""
       
        if self.controlled_variable == "ratio":
            ratio = self.internal_parameters["nucleus_intensity"] / np.maximum(self.internal_parameters["cytosol_intensity"], 1e-4)
            self.internal_parameters["ratio"] = ratio
            self.internal_parameters["controlled_variable"] = ratio
        elif self.normalization == "range":
            self.internal_parameters["controlled_variable"] = ((self.internal_parameters[self.controlled_variable] - self.internal_parameters["minimum_int_measurement"]) /
                                                                     (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]))
        elif self.normalization == "max":
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable] / self.internal_parameters["initial_measurement"]
        else:
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable]

    def controller_step(self):
        """Compute the desired irradiance in mW/cm2 using a PID controller"""
        self.get_setpoint()         # Update setpoint based on time
        self.process_estimators()   # Normalize controlled variable if needed

        # scheduling variable
        if self.controlled_variable == "cytosol_intensity" and self.normalization == "range":
            sch_var = 1 - self.controlled_parameters["setpoint"]
        else:
            sch_var = self.controlled_parameters["setpoint"]
        
        # Compute control output
        self.desired_u, _ = self.controller.step(
            self.internal_parameters["controlled_variable"],
            self.controlled_parameters["setpoint"],
            prev_control_applied=self.controlled_parameters["applied_irradiance"],
            scheduling_variable=sch_var
        )

    def reset(self):
        self.controller.reset()

class LEXYCell_LQR(LEXYCell):
    """LQR for LEXY Cells. Can be used for characterization and normalization"""
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict] = None,
                 model_config: Optional[Dict] = None):
        super().__init__(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                        init_power, shape, controller_config, model_config)

        if controlled_variable != "nucleus_intensity":
            print("Warning: LQR LEXY controller only supports controlled variable 'nucleus_intensity'")

        if normalization_strategy != "max":
            print("Warning: LQR LEXY controller only supports 'max' normalization strategy, setpoints are converted to max normalization.")

        self.dt = 15
        self.offsets = {
            "u": 0.1
        }

        Q = np.diag(np.asarray(controller_config["state_cost_LQR"], dtype=np.float64))
        R = np.diag(np.asarray(controller_config["input_cost_LQR"], dtype=np.float64))
        Q_kalman = np.diag(np.asarray(controller_config["state_covariance_LQR"], dtype=np.float64))
        R_kalman = np.diag(np.asarray(controller_config["measurement_covariance_LQR"], dtype=np.float64))

        [A, N, x0] = get_LEXY_model(model_config)

        A_discretized = scipy.linalg.expm((A + self.offsets["u"] * N)* self.dt) 
        self.offsets["x"] = scipy.linalg.expm((A + self.offsets["u"] * N)* 1e6) @ x0
        self.offsets["y"] = (np.array([[1, 1, 0, 0]]) @ self.offsets["x"])[0,0]

        # Removal of unit eigenvalue
        e, T = scipy.linalg.eig(A_discretized)
        if np.any(np.iscomplex(e)):
            print("Warning: Complex mode in A-matrix of dynamics for LQR; Controller might behave unexpected.")
        T_inv = np.linalg.inv(T)
        unit_idx = np.argmin(np.abs(e - 1.0)) # Find index associated to unit eigenvalue
        A_diagonalized = np.diag(np.delete(np.real(e), unit_idx))

        # Compute linearization
        F = lambda x,u : scipy.linalg.expm((A + u * N)* self.dt) @ x
        h = 1e-5

        B_lin = (F(self.offsets["x"], self.offsets["u"] + h) - F(self.offsets["x"], self.offsets["u"] - h)) / (2*h) # Central difference estimate for linearization of input
        B_diagonalized = np.delete(T_inv @ B_lin, unit_idx, axis=0)
        C_diagonalized = np.delete(np.array([[1, 1, 0, 0]]) @ T, unit_idx, axis=1)
        z_lin = np.delete(T_inv @ self.offsets["x"], unit_idx, axis=0)


        nz = 3  # number of states

        # Define matrices associated with exogenous system
        f = 2.0 * np.pi * 1e-4 # 8.4 * 10^-3 Hz Frequency for sinusoidal tracking
        
        # 2 disturbance states, 1 constant reference state, 1 ramp state and 1 sinusoidal reference state
        auxiliary_S = scipy.linalg.block_diag(0.999*np.eye(3), scipy.linalg.expm(self.dt * np.array([[-1e-4, f], [-f, -1e-4]])))
        
        nw = auxiliary_S.shape[0]               # number of auxiliary states
        auxiliary_Bw = np.zeros((nz,nw))        # Disturbance acting on system state
        auxiliary_Bw[2,0] = 1
        auxiliary_Cw = np.array([[0, 1, 0, 0, 0]]) # Disturbance acting on measurement
        auxiliary_Cr = np.array([[0, 0, 1, 1, 0]]) # Reference generation

        # Compute LQR gain
        self.Kz, _, _ = control.dlqr(A_diagonalized, B_diagonalized, Q, R)

        # Solve regulator equations
        M = np.block([[A_diagonalized, B_diagonalized], [C_diagonalized, np.zeros((1,1))]])
        PiGamma_vectorized = np.linalg.solve( np.kron(np.eye(nw), M) - scipy.linalg.kron(auxiliary_S.T, scipy.linalg.block_diag(np.eye(nz), 0)) , -np.vstack([auxiliary_Bw, auxiliary_Cw - auxiliary_Cr]).reshape((-1,1), order='F') )
        PiGamma = PiGamma_vectorized.reshape((nz+1, nw), order='F')

        Pi = PiGamma[:nz, :]
        Gamma = PiGamma[nz:, :]

        # Compute feedforward gain 
        self.KwKr = Gamma + self.Kz @ Pi

        # Regulator equation should be solved.
        error = M @ np.vstack((Pi, Gamma)) - np.vstack((Pi, np.zeros_like(Gamma))) @ auxiliary_S + np.vstack((auxiliary_Bw, auxiliary_Cw - auxiliary_Cr))
        if not np.allclose(error, 0):
            print("Warning: Incorrect solution found for regulator equations. This might lead to unexpected behaviour.")

        # Initialize Kalman filter
        self.kalman_filter = KalmanFilter(A= np.block([[A_diagonalized, auxiliary_Bw], [np.zeros((nw, nz)), auxiliary_S]]),
                                            B= np.block([[B_diagonalized], [np.zeros((nw,1))]]),
                                            C= np.block([[C_diagonalized, np.zeros((1,nw))], [np.zeros((1,nz)), auxiliary_Cr]]),
                                            D= np.zeros((2,1)),
                                            Q= Q_kalman,
                                            R= R_kalman,
                                            x0 = np.vstack((z_lin, np.zeros((nw,1)))),
                                            P0 = 0.1 * np.eye(nz+nw))

   
    def process_estimators(self):
        
        # Normalize against maximum intensity
        if self.normalization == "max":
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable] / self.internal_parameters["initial_measurement"]
            setpoint = self.controlled_parameters["setpoint"]

        elif self.normalization == "range":
            self.internal_parameters["controlled_variable"] = ((self.internal_parameters[self.controlled_variable] - self.internal_parameters["minimum_int_measurement"]) /
                                                                     (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]))
            
            setpoint = (self.controlled_parameters["setpoint"] * (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]) + self.internal_parameters["minimum_int_measurement"] ) / self.internal_parameters["initial_measurement"]
        else:
            # No normalization of setpoint, i.e., convert to max normalization
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable]
            setpoint = self.controlled_parameters["setpoint"] / self.internal_parameters["initial_measurement"]

        # Legacy support for ratio control
        if self.controlled_variable == "ratio":
            self.internal_parameters["controlled_variable"] = self.internal_parameters["nucleus_intensity"] / np.maximum(self.internal_parameters["cytosol_intensity"], 1e-4)
            setpoint = self.controlled_parameters["setpoint"] * (self.internal_parameters["cytosol_intensity"] / self.internal_parameters["initial_measurement"])

        # Execute kalman filter step
        self.kalman_filter.predict(u = np.array([[self.controlled_parameters["applied_irradiance"] - self.offsets["u"]]]))
        self.kalman_filter.update(y = np.array([[self.internal_parameters["nucleus_intensity"] / self.internal_parameters["initial_measurement"] - self.offsets["y"]], [setpoint - self.offsets["y"]]]))

        self.internal_parameters["yhat"] = np.real(self.kalman_filter.C @ self.kalman_filter.x)[0,0] + self.offsets["y"]

        return self.kalman_filter.x[:3], self.kalman_filter.x[3:]

    def controller_step(self):
        # Implement the LQR control step (i.e. set desired_u to setpoint)
        self.get_setpoint()
        z, w = self.process_estimators()    # Update Kalman filter estimate

        # Compute controller components. Reduce to number from numpy array
        self.internal_parameters["LQR_feedforward"] = np.real(self.KwKr @ w)[0,0]
        self.internal_parameters["LQR_feedback"] = np.real(- self.Kz @ z)[0,0]

        self.desired_u = self.internal_parameters["LQR_feedforward"] + self.internal_parameters["LQR_feedback"] + self.offsets["u"]

    def reset(self):
        # Reset Kalman filter
        self.kalman_filter.reset()

class LEXYCell_MPC(LEXYCell):
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict] = None,
                 model_config: Optional[Dict] = None):
        super().__init__(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                        init_power, shape, controller_config, model_config)

        if controlled_variable != "nucleus_intensity":
            print("Warning: MPC LEXY controller only supports controlled variable 'nucleus_intensity'")

        if normalization_strategy != "max":
            print("Warning: MPC LEXY controller only supports 'max' normalization strategy, setpoints are converted to max normalization.")


        self.dt = 15
        Q = np.diag(np.asarray(controller_config["state_cost"], dtype=np.float64))
        R = np.diag(np.asarray(controller_config["input_cost"], dtype=np.float64))
        Q_kalman = np.diag(np.asarray(controller_config["state_covariance"], dtype=np.float64))
        R_kalman = np.diag(np.asarray(controller_config["measurement_covariance"], dtype=np.float64))

        A, N, x0 = get_LEXY_model(model_config)

        C = np.array([[1, 1, 0, 0, 1]])

        S_dist = 0
        x0 = np.vstack([x0, np.array([0.0]).reshape((-1,1))]) # Initial state + disturbance states
        self.initial_controller_state = np.array(x0, copy=True)

        
        self.horizon = controller_config["prediction_horizon"]
        self.reference_lookahead = controller_config.get("reference_lookahead", False)

        # Model handles for EKF
        M = lambda u : np.block([[ A + np.atleast_1d(u)[0]  * N, np.zeros((A.shape[0], 1))], 
                                    [np.zeros((1, A.shape[1])), S_dist]])

        # transition_func = lambda x, u : np.block([[scipy.linalg.expm((A + u * N) * self.dt), B_dist], [np.zeros((S_dist.shape[0], A.shape[1])), S_dist]]) @ x
        transition_func = lambda x, u : scipy.linalg.expm( self.dt * M(u)) @ x
        transition_jacobian = lambda x, u : scipy.linalg.expm( self.dt * M(u) )

        measurement_func = lambda x : C @ x
        # transition_jacobian = lambda x, u : np.block([[scipy.linalg.expm((A + u * N) * self.dt) , B_dist], [np.zeros((S_dist.shape[0], A.shape[1])), S_dist]])
        measurement_jacobian = lambda x : C

        # Casadi model handles for do-mpc
        transition_func_casadi = lambda x, u : casadi.mtimes(casadi.vertcat(casadi.horzcat( A + u * N , np.zeros((A.shape[0],1))), 
                                                              np.zeros((1, x0.shape[0]))), x)
        measurement_func_casadi = lambda x : casadi.mtimes(C, x)

        self.kalman_filter = ExtendedKalmanFilter(transition_func, measurement_func, transition_jacobian, measurement_jacobian, Q_kalman, R_kalman, x0)
        self.mpc_model = MPC.create_mpc_model(transition_func_casadi, measurement_func_casadi, A.shape[0] + 1, 1, eq_est=True)

        u_min, u_max = controller_config["irradiance_bounds"]

        def get_target_u(y_ref, y_dist, x0_init=0):
            target = float(y_ref - y_dist)

            # Solve steady-state condition (A + u * N) x = 0 with sum(x) = 1
            def y_err(u_val):
                M_aug = (A + u_val * N).copy()
                M_aug[-1, :] = 1.0
                x_ss = np.linalg.solve(M_aug, np.array([0.0, 0.0, 0.0, 1.0]))
                return float(x_ss[0] + x_ss[1] - target)

            if y_err(u_min) <= 0.0:
                return float(u_min)
            if y_err(u_max) >= 0.0:
                return float(u_max)

            return float(scipy.optimize.brentq(y_err, u_min, u_max, xtol=0.01, maxiter=5, disp=False))
            
        self.get_target_u = get_target_u



        # TODO: Take irradiance bounds from calibration
        self.controller, self.reference_template = MPC.setup_do_mpc_tracking(self.mpc_model,
                                                       self.dt,
                                                       prediction_horizon =  controller_config["prediction_horizon"],
                                                       input_bounds = controller_config["irradiance_bounds"],
                                                       Q = Q,
                                                       R = R,
                                                       input_derivative_cost = controller_config["input_derivative_cost"],
                                                       setup = True)
        self.controller.x0 = x0
        self.controller.set_initial_guess()

    def get_setpoint_array(self, at_time):
        """Get setpoint array at specified time points"""
        self.setpoints = np.empty((len(at_time)))

        #TODO: Optimize setpoint search, standardize with get_setpoint
        for i, time in enumerate(at_time):
            setpoint = [item[1] for item in self.smart_loop_parameters['setpoint_array'] if time > item[0]]

            if len(setpoint)<1:
                if 'nucleus' in self.controlled_variable:
                    self.setpoints[i] = 1
                else:
                    self.setpoints[i] = 0
            else:
                self.setpoints[i] = setpoint[-1]

    def process_estimators(self):
        """Normalize the controlled variable"""

        self.get_setpoint()

        if self.reference_lookahead:
            self.get_setpoint_array([self.time_passed + i * self.dt for i in range(self.horizon+1)])
        else:
            self.get_setpoint_array([self.time_passed + self.dt for i in range(self.horizon + 1)])

        # Normalize against maximum intensity
        if self.normalization == "max":
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable] / self.internal_parameters["initial_measurement"]

        elif self.normalization == "range":
            self.internal_parameters["controlled_variable"] = ((self.internal_parameters[self.controlled_variable] - self.internal_parameters["minimum_int_measurement"]) /
                                                                     (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]))
            
            self.setpoints = (self.setpoints * (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]) + self.internal_parameters["minimum_int_measurement"] ) / self.internal_parameters["initial_measurement"]
        else:
            # No normalization of setpoint, i.e., convert to max normalization
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable]
            self.setpoints = self.setpoints / self.internal_parameters["initial_measurement"]

        # Legacy support for ratio control
        if self.controlled_variable == "ratio":
            self.internal_parameters["controlled_variable"] = self.internal_parameters["nucleus_intensity"] / np.maximum(self.internal_parameters["cytosol_intensity"], 1e-4)
            self.setpoints = self.setpoints * (self.internal_parameters["cytosol_intensity"] / self.internal_parameters["initial_measurement"])

        # Execute kalman filter step
        self.kalman_filter.predict(u = np.array([[self.controlled_parameters["applied_irradiance"]]]))
        self.kalman_filter.update(y = np.array([[self.internal_parameters["nucleus_intensity"] / self.internal_parameters["initial_measurement"] ]]))
        self.internal_parameters["yhat"] = self.kalman_filter.yhat[0,0]

        for k in range(len(self.setpoints)):
            self.reference_template["_tvp", k, "reference"] = self.setpoints[k]
            self.reference_template["_tvp", k, "equilibrium"] = self.get_target_u(self.setpoints[k], self.kalman_filter.x[-1,0])

            
    def controller_step(self):
        self.process_estimators()

        irradiance = self.controller.make_step(self.kalman_filter.x)[0,0]
        self.desired_u = irradiance

    def reset(self):
        self.kalman_filter.reset()
        self.controller.x0 = np.array(self.initial_controller_state, copy=True)
        self.controller.set_initial_guess()
        self.controlled_parameters["applied_irradiance"] = 0.0
        # self.controller.reset() #TODO check with do-mpc what proper implementation would be
        
class LEXYCell_DMPC(LEXYCell):
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy,
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict] = None,
                 model_config: Optional[Dict] = None):
        super().__init__(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                        init_power, shape, controller_config, model_config)

        self.dt = 15
        Q = np.diag(np.asarray(controller_config["state_cost"], dtype=np.float64))
        R = np.diag(np.asarray(controller_config["input_cost"], dtype=np.float64))

        # onnx (and the do-mpc fork with ONNX Identity/Div/Gather support) are only needed
        # for DMPC: install them with  pip install -e .[dmpc]
        try:
            import onnx
        except ImportError as e:
            raise ImportError("The DMPC controller needs onnx and the do-mpc fork: pip install -e .[dmpc]") from e

        onnx_dir = Path(__file__).resolve().parents[1] / "Controllers" / "LEXY_Model"
        self.encoder = onnx.load(onnx_dir / "2026-10-22_subnet_encoder.onnx")
        self.decoder = onnx.load(onnx_dir / "2026-10-22_subnet_decoder.onnx")
        self.model = onnx.load(onnx_dir / "2026-10-22_subnet_model.onnx")

        self.encoder_converter = do_mpc.sysid.ONNXConversion(self.encoder)
        self.decoder_converter = do_mpc.sysid.ONNXConversion(self.decoder)
        self.model_converter = do_mpc.sysid.ONNXConversion(self.model)
        

        self.history_length = 4 # regressive horizon
        self.horizon = controller_config["prediction_horizon"]
        self.reference_lookahead = controller_config.get("reference_lookahead", False)
        self.internal_parameters["disturbance_estimate"] = 0
        
        def transition_func_casadi(x, u):
            self.model_converter.convert(state_est=x.T, input=u.T)
            return self.model_converter["output"].T
        
        def measurement_func_casadi(x):
            self.decoder_converter.convert(state_est=x.T)
            return self.decoder_converter["output"]

        # Create mpc model from onnx definitions
        # SUBNET f maps (x_k, u_k) directly to x_{k+1}; it is a discrete-time
        # transition, not a continuous-time derivative.
        self.mpc_model = MPC.create_mpc_model(
            transition_func_casadi, measurement_func_casadi, 4, 1, dt=self.dt, dist=True
        )
        self.past_input = np.zeros((self.history_length, 1))
        self.past_meas = np.ones((self.history_length, 1))

        # Update measurement sequence used in decoder
        self.encoder_converter.convert(past_measured=self.past_meas, past_input=self.past_input)

        self.controller, self.tvp_template = MPC.setup_do_mpc_tracking(self.mpc_model,
                                                       self.dt,
                                                       prediction_horizon =  controller_config["prediction_horizon"],
                                                       input_bounds = controller_config["irradiance_bounds"],
                                                       Q = Q,
                                                       R = R,
                                                       input_derivative_cost = controller_config["input_derivative_cost"],
                                                       setup = True)
        self.controller.set_initial_guess()
        
    def get_setpoint_array(self, at_time):
        """Get setpoint array at specified time points"""
        self.setpoints = np.empty((len(at_time)))

        #TODO: Optimize setpoint search, standardize with get_setpoint
        for i, time in enumerate(at_time):
            setpoint = [item[1] for item in self.smart_loop_parameters['setpoint_array'] if time > item[0]]

            if len(setpoint)<1:
                if 'nucleus' in self.controlled_variable:
                    self.setpoints[i] = 1
                else:
                    self.setpoints[i] = 0
            else:
                self.setpoints[i] = setpoint[-1]

    def process_estimators(self):
        """Normalize the controlled variable"""

        self.get_setpoint()

        if self.reference_lookahead:
            self.get_setpoint_array([self.time_passed + i * self.dt for i in range(self.horizon+1)])
        else:
            self.get_setpoint_array([self.time_passed + self.dt for i in range(self.horizon + 1)])

        # Normalize against maximum intensity
        if self.normalization == "max":
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable] / self.internal_parameters["initial_measurement"]

        elif self.normalization == "range":
            self.internal_parameters["controlled_variable"] = ((self.internal_parameters[self.controlled_variable] - self.internal_parameters["minimum_int_measurement"]) /
                                                                        (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]))
            
            self.setpoints = (self.setpoints * (self.internal_parameters["maximum_int_measurement"] - self.internal_parameters["minimum_int_measurement"]) + self.internal_parameters["minimum_int_measurement"] ) / self.internal_parameters["initial_measurement"]
        else:
            # No normalization of setpoint, i.e., convert to max normalization
            self.internal_parameters["controlled_variable"] = self.internal_parameters[self.controlled_variable]
            self.setpoints = self.setpoints / self.internal_parameters["initial_measurement"]

        # Legacy support for ratio control
        if self.controlled_variable == "ratio":
            self.internal_parameters["controlled_variable"] = self.internal_parameters["nucleus_intensity"] / np.maximum(self.internal_parameters["cytosol_intensity"], 1e-4)
            self.setpoints = self.setpoints * (self.internal_parameters["cytosol_intensity"] / self.internal_parameters["initial_measurement"])

        # Make prediction based on past measurements for current state for a disturbance estimate 
        self.model_converter.convert(state_est=self.encoder_converter["output"], input=np.array([self.controlled_parameters["applied_irradiance"]]))
        self.decoder_converter.convert(state_est=self.model_converter["output"])

        # Estimate an additive output bias from the one-step prediction residual.
        predicted_output = float(np.asarray(self.decoder_converter["output"]).squeeze())
        measured_output = float(self.internal_parameters["controlled_variable"])
        observer_gain = 1.0
        self.internal_parameters["disturbance_estimate"] += observer_gain * (measured_output - (predicted_output + self.internal_parameters["disturbance_estimate"]))

        # Update measurement and input regressive vectors
        self.past_meas[:-1] = self.past_meas[1:]
        self.past_meas[-1] = self.internal_parameters["controlled_variable"]

        self.past_input[:-1] = self.past_input[1:]
        self.past_input[-1] = self.controlled_parameters["applied_irradiance"]

        # Update measurement sequence used in decoder
        self.encoder_converter.convert(past_measured=self.past_meas, past_input=self.past_input)

        # Update decoder coming in with latest measurement for current measurement estimate
        self.decoder_converter.convert(state_est=self.encoder_converter["output"])

        self.internal_parameters["yhat"] = self.decoder_converter["output"]

        # disturbance estimate
        for k in range(len(self.setpoints)):
            self.tvp_template["_tvp", k, "reference"] = self.setpoints[k]
            self.tvp_template["_tvp", k, "disturbance"] = self.internal_parameters["disturbance_estimate"]
            
    def controller_step(self):
        self.process_estimators()

        x = self.encoder_converter["output"]
        irradiance = self.controller.make_step(x)[0,0]
        self.desired_u = irradiance

    def reset(self):
        self.controller.x0 = np.zeros((4,1))
        self.past_input = np.zeros((self.history_length, 1))
        self.past_meas = np.ones((self.history_length, 1))
        self.controller.set_initial_guess()
        self.controlled_parameters["applied_irradiance"] = 0.0
        self.internal_parameters["disturbance_estimate"] = 0.0
        # self.controller.reset() #TODO check with do-mpc what proper implementation would be
            

class LEXYCell_OpenLoop(LEXYCell):
    """Open Loop for LEXY Cells. Can be used for characterization and normalization"""
    def __init__(self,
                 setpoint_array,
                 controlled_variable,
                 normalization_strategy, 
                 normalization_parameters,
                 init_power,
                 shape,
                 controller_config: Optional[Dict] = None,
                 model_config: Optional[Dict] = None):
        super().__init__(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                        init_power, shape, controller_config, model_config)

    def controller_step(self):
        # Implement the open-loop control step (i.e. set desired_u to setpoint)
        self.get_setpoint()
        self.desired_u = self.controlled_parameters["setpoint"]

def create_lexy_cell(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters, 
                    init_power, shape, controller_config, model_config, controller_type = "OpenLoop"):
    """
    Constructor function to create the appropriate LEXYCell subclass based on controller configuration, and pass forward any required configuration.
    
    parameters:
        setpoint_array: (list of tuples) sequence of setpoints over time in seconds [(time, setpoint)]
        controlled_variable: (string) variable to be controlled
        normalization_parameters: (list) parameters for normalization [min,max]
        init_power: (int) initial LED power
        shape: (tuple) shape of the image
        controller_config: (dictionary) configuration for the controller
        controller_type: (string) type of controller to use ('PID', 'GS', 'OpenLoop', 'LQR', 'MPC', 'DMPC')

    returns: 
        LEXYCell subclass instance (LEXYCell_PID or LEXYCell_OpenLoop)
    """
    # Legacy names (former PID_LEXY_SAM model): 'normalized_<var>' means <var> with min-max ('range') normalization
    if str(controlled_variable).startswith('normalized_'):
        controlled_variable = controlled_variable[len('normalized_'):]
        normalization_strategy = 'range'

    if controller_type == 'PID':
        # Older configurations switched gain scheduling on with pid_config.use_gainscheduling;
        # it is now its own controller type
        if controller_config["pid_config"].get("use_gainscheduling"):
            print("Warning: pid_config.use_gainscheduling is no longer used. "
                  "Set controller_type to 'GS' for a gain-scheduled PID; using a standard PID.")
        return LEXYCell_PID(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                           init_power, shape, controller_config["pid_config"], model_config,
                           use_gainscheduling=False)
    elif controller_type == 'GS':
        return LEXYCell_PID(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                           init_power, shape, controller_config["pid_config"], model_config,
                           use_gainscheduling=True)
    elif controller_type == 'OpenLoop':
        return LEXYCell_OpenLoop(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                                init_power, shape)
    elif controller_type == 'LQR':
        return LEXYCell_LQR(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                           init_power, shape, controller_config["lqr_config"], model_config)
    elif controller_type == 'MPC':
        return LEXYCell_MPC(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                           init_power, shape, controller_config["mpc_config"], model_config)
    elif controller_type == "DMPC":
        return LEXYCell_DMPC(setpoint_array, controlled_variable, normalization_strategy, normalization_parameters,
                           init_power, shape, controller_config["mpc_config"], model_config)
    else:
        raise ValueError(f"Unknown controller type: {controller_type}")


class LEXY_SAM(AbstractModel):
    def __init__(self, im_height, im_width, functionalities=None):
        """
            Model that automatically illuminates the cell edge in a set direction and changes direction after a set
            number of frames.

            Parameters
            ----------
            :param im_height: (positive int) height of the processed image
            :param im_width: (positive int) width of the processed image
            :param functionalities: (dictionary) extra functions for every model. For now: change setpoint after
            some time
        """

        # create variables for processed image (empty array image & modulator image, flag for area_check)
        self.processed_image = np.zeros((im_height, im_width))
        self.measurement_time = time.time() # log the time at which measurements are taken to keep track of output -> control input delay

        self.mod_image = np.zeros((im_height, im_width))
        self.area_check = False

        #get segmentation class
        models_module = importlib.import_module('UU_SmartMicroscopy.segmentation.{}'.format(functionalities['segmentation']))
        class_ = getattr(models_module, functionalities['segmentation'])
        self.modelCell = class_()

        #segmentation model
        self.maskReady = False
        self.initMeas = False
        self.id_x,self.id_y = 0,0

        self.file_name = functionalities['file_name']

        # create variables for LED control (frame counts, LED power, file, error array)
        self.frame_count = 0
        self.led_power = 0
        self.init_power = 0
        self.file = None
        self.e_array = []

        #tuple for segmentation of nucleus (previous,current)
        self.mask_nuc_filter = [0,0]
        self.area_nuc = np.nan

        # Assign values from functionalities. Assign default of no input
        if functionalities is not None:
            self.led_power = functionalities['init_power']
            self.init_power = functionalities['init_power']
            setpoint_array = functionalities['setpoint_array']
            # LEXY_parameters = functionalities['PID_coef']
            self.illuminate_nucleus = functionalities['illuminate_nucleus']
            # older configurations have no illuminate_disk and always illuminated a disc
            self.illuminate_disk = functionalities.get("illuminate_disk", True)
            att = functionalities['attenuation']
            # use_gainscheduling = functionalities['use_gainscheduling']
            # use_antiwindup = functionalities['use_antiwindup']
            controlled_variable = functionalities['LEXY_control_parameter']
            self.cellSize = functionalities['cell_size']
            self.nucleusSize = functionalities['nucleus_size']
            self.hh_c = self.cellSize[0]//2
            self.wh_c = self.cellSize[1]//2
            self.hh_n = self.nucleusSize[0]//2
            self.wh_n = self.nucleusSize[1]//2
            normalization_parameters = functionalities['LEXY_normalization_parameters']
            exposure_time = functionalities['exposure_time']
            excitation_intensity = functionalities["fluorescence_excitation_intensity"]
            self.microscope=functionalities.get('scope_type')
            #profile of the microscope (configs/microscopes.json), resolved by the use case
            microscope_profile = functionalities.get('microscope_profile')

            controller_type = functionalities["controller_type"]

            # assign default values if some parameters are missing
            if not setpoint_array:
                setpoint_array = [(0, 0.1)]
            # elif setpoint_array[0][0] != 0:
            #     setpoint_array.insert((0, 0.1))
            if not att:
                att = 0.0

            if not self.microscope:
                self.microscope = None

        else:
            # assign values if whole dictionary missing
            setpoint_array = [(0, 0.1)]
            # LEXY_parameters = [0.1, 0.1, 0.1, 15]
            self.illuminate_nucleus = True
            self.illuminate_disk = False
            # use_gainscheduling = False
            # use_antiwindup = False
            att = 0.0
            controlled_variable = "nucleus_intensity"
            self.hh_c, self.wh_c = 250,250
            self.hh_n, self.wh_n = 100,100
            normalization_parameters = [200.0, 3000.0]
            exposure_time = 100
            excitation_intensity = 5
            self.microscope = None
            microscope_profile = None
            controller_type = None

        #LED power -> irradiance calibration of the microscope: the led_calibration of its
        #profile, looked up by key when the profile was not passed in
        if microscope_profile is None and self.microscope:
            microscope_profile = microscopes.get_profile(self.microscope)
        led_cal = microscope_profile.get('led_calibration') if microscope_profile else None

        #attenuation correction
        self.ODfit = att
        self.calibration = calibration(led_cal, self.ODfit, self.microscope)

        # loop control: variables to change parameters (e.g. LED intensity) after certain loops
        self.smart_loop_parameters = {
            "setpoint_array": setpoint_array,  # array of tuples to change setpoint at a certain time (in seconds)
            "counter": time.time(),  # time counter
        }

        # controlled parameters - parameters related to the control of the cell
        self.controlled_parameters = {
            "id": np.array([0, 0]),  # position to get new id of segmented cell
            "id_set": False,  # flag to set new id of segmented cell
            "led_set": False,  # flag to set LED on
        }

        # parameters for control - commands relating the GUI to the control model!
        self.parameter_controls = {
            "double_left": "id",  # position of double left click - new id position
            "double_left_set": "id_set",  # double left click boolean - change id of segmented area
            "textbox": "target_nucleus_intensity",  # ill-shape text input: control setpoint
            "right": None,  # position of right click - None
            "right_set": None  # right click boolean - None
        }

        # internal parameters for the model
        # NOTE: normalization bounds are deliberately NOT stored here. They are per-cell
        # ([min,max] for each cell) and only meaningful on the cell objects, which already
        # hold them. The model-level copies that used to sit here indexed the per-cell LIST,
        # so they held another cell's [min,max] pair rather than a scalar bound, and nothing
        # ever read them. process_estimators() reads them from the cell, not from here.
        self.internal_parameters = {
            "segment_id": [1,1],  # label/id of the segment to consider
            "normalized_nucleus_intensity": 1.0, # Normalized mean nucleus intensity
            "initial_measurement": 1.0, # Initial measurement of controlled variable, used for defining setpoints
            "bg": 1.0,  # background value
            "ratio": 1,  # concentration ratio between nucleus and cytosol
            "nucleus_intensity": 1.0,  # Mean intensity measured in nucleus
            "cytosol_intensity": 1.0,  # Mean intensity measured in cytosol
            "led_power": self.led_power,  # Computed LED power sent to the LED module
            "max_led_power": 255,  # Maximum BIT power
            "min_led_power": 0, # Minimum BIT power
            "attenuation": 10**(-1*att),  # Configured attenuation - calculated from OD of the filter
            "controller_type": controller_type,  # PID controller (kP, kI, kD, imaging interval[s])
            "exposure_time": exposure_time,                 # Exposure time used in imaging
            "excitation_intensity": excitation_intensity,   # LED power sent to the fluorescence excitation light
        }

        #drop menu GUI list
        self.menu_list = [
            "Unassigned",
            "Select cell",
            "Unassigned",
            "Unassigned"
        ]
            
        #define cell to be selected!
        self.num_cells = functionalities["num_cells"] 
        self.current_cell = 0

        #array of boxes for SAM
        self.setup_array = []

        #create cell objects same number as setpoint arrays
        self.cells = []

        # Use calibration for MPC irradiance bounds
        functionalities["mpc_config"]["irradiance_bounds"] = (0.0, self.calibration.max_irradiance)

        for i in range(self.num_cells):
            cell_controller_type = (
                controller_type[i % len(controller_type)]
                if isinstance(controller_type, list) and len(controller_type) > 0
                else (controller_type if controller_type is not None else "OpenLoop")
            )
       
            # Use factory function to create appropriate cell type
            cell = create_lexy_cell(
                setpoint_array=setpoint_array[i % len(setpoint_array)],
                controlled_variable=controlled_variable[i % len(controlled_variable)],
                normalization_strategy=functionalities['LEXY_normalization'][i % len(functionalities['LEXY_normalization'])],
                normalization_parameters=normalization_parameters[i % len(normalization_parameters)],
                init_power=self.led_power,
                shape=(im_height, im_width),
                controller_config= functionalities,
                model_config = functionalities["model_parameters"],
                controller_type = cell_controller_type,
            )
            self.cells.append(cell)

        #print click order:
        print('---LEXY EXPERIMENTS---')
        print('TO SEGMENT: double left click the cell.')

    def process_step(self, cam_image): 
        """
            Image processing of the camera image.
            Here we segment the cell and separate two areas: one for the nucleus (modulator image) and other for the
            cytosol (processed image). Furthermore, we use the areas of the cytosol, the nucleus, and the background to
            calculate concentrations. No return value, just changes the internal variable processed_image. Can be
            considered as extracting the measurement values from the image.

            Parameters
            ----------
            :param cam_image:  (2D array uint8) image collected from camera
        """

        self.measurement_time = time.time()

        #if the id_set flag is on, update segment_id based on the processed image, taking the coordinates from the controlled_parameters id, and set flag id_set off
        if self.controlled_parameters["id_set"]:

            #increase index of current cell. 
            #XXX This should be rewritten to be better understandable: current_cell is 0, both initially, and when the first cell is added. Afterwards incremented normally
            #XXX Also: Taking a modulo here leads to overwriting the first cells but internal parameters of that cell are not updated correctly.
            if not (self.current_cell==0 and len(self.setup_array)==0) and not self.cells[self.current_cell].maskReady:
                self.current_cell = (self.current_cell+1)%self.num_cells

            #get click position
            self.controlled_parameters["id_set"] = False
            self.initMeas = True
            id_x, id_y= self.controlled_parameters["id"]

            #add position to array of regions
            if len(self.setup_array)>=2*self.num_cells:
                self.setup_array[self.current_cell] = [[id_y-self.hh_n, id_x-self.wh_n, id_y+self.hh_n, id_x+self.wh_n],
                                                       [id_y-self.hh_c, id_x-self.wh_c, id_y+self.hh_c, id_x+self.wh_c]]
            else:
                self.setup_array.append([id_y-self.hh_n, id_x-self.wh_n, id_y+self.hh_n, id_x+self.wh_n])
                self.setup_array.append([id_y-self.hh_c, id_x-self.wh_c, id_y+self.hh_c, id_x+self.wh_c])

            #set regions array to SAM
            # self.model.setImage(np.int32(self.processed_image_list[0])[np.newaxis]) #XXX
            self.modelCell.setup(np.array(self.setup_array))             # box for initial frame
            print('[CELL {0}] Setting SAM segmentation...'.format(self.current_cell))

            # Reset cell
            self.cells[self.current_cell].reset()

        #get segmentation of cell and nucleus - considering time filtering as well
        self.mask_cell, self.mask_nucleus = self.get_segmentation(cam_image)

        #should we consider all or only until current cell?
        if len(self.setup_array)//2==self.num_cells:
            self.cells_ready = self.num_cells
        else:
            self.cells_ready = self.current_cell+1

        #get background mask and erode for every cell
        bkg_mask = np.zeros_like(self.mask_cell[0], dtype=bool)

        for nCell in range(self.cells_ready):
            bkg_mask += scipy.ndimage.binary_fill_holes(self.mask_cell[nCell]==self.internal_parameters["segment_id"][1])
        bkg_mask = scipy.ndimage.binary_erosion(bkg_mask==0,iterations=5)

        #get background value bg for every cell
        if np.median(cam_image[bkg_mask]) is not None:
            self.internal_parameters["bg"] = np.median(cam_image[bkg_mask])
        if self.file is None:
            print('Background value: '+str(self.internal_parameters["bg"]))

        # if self.cells[self.current_cell].maskReady:
        cell_images = [[],[]]
        for nCell in range(self.cells_ready):
            
            #get initial mask for nucleus and cytosol
            self.cells[nCell].internal_parameters["nucleus"] = (self.mask_nucleus[nCell]==self.internal_parameters["segment_id"][0])
            self.cells[nCell].internal_parameters["cytosol"] = (self.mask_cell[nCell]==self.internal_parameters["segment_id"][1])

            #temp mask of dilated nucleus
            dilatedNucleus = 1*scipy.ndimage.binary_dilation(self.cells[nCell].internal_parameters["nucleus"],iterations=25)

            #erode masks to avoid borders
            self.cells[nCell].internal_parameters["nucleus"] = 1*scipy.ndimage.binary_erosion(self.cells[nCell].internal_parameters["nucleus"],iterations=15) #XXX 20x
            self.cells[nCell].internal_parameters["cytosol"] = 1*scipy.ndimage.binary_erosion(self.cells[nCell].internal_parameters["cytosol"],iterations=5)

            #substract dilated nucleus to cytosol
            self.cells[nCell].internal_parameters["cytosol"] = 1*((self.cells[nCell].internal_parameters["cytosol"]-dilatedNucleus)==1)

            cell_images[0].append([self.cells[nCell].internal_parameters["cytosol"]])
            cell_images[1].append([self.cells[nCell].internal_parameters["nucleus"]])

            # get average pixel value of the illumination area, i.e., in the nucleus (concentration in),
            # and of the area of the cytosol, i.e., outside the nucleus (concentration out).
            # An empty mask keeps the previous value: a NaN would stick in the PID integrator.
            nucleus_px = cam_image[self.cells[nCell].internal_parameters["nucleus"] != 0]
            cytosol_px = cam_image[self.cells[nCell].internal_parameters["cytosol"] != 0]
            c_i = np.mean(nucleus_px) if nucleus_px.size else self.cells[nCell].internal_parameters.get("last_c_i", 0.0)
            c_o = np.mean(cytosol_px) if cytosol_px.size else self.cells[nCell].internal_parameters.get("last_c_o", 0.0)
            self.cells[nCell].internal_parameters["last_c_i"] = c_i
            self.cells[nCell].internal_parameters["last_c_o"] = c_o

            # Store mean measured intensity in nucleus and cytosol
            self.cells[nCell].internal_parameters["nucleus_intensity"] = c_i - self.internal_parameters["bg"]
            self.cells[nCell].internal_parameters["cytosol_intensity"] = c_o - self.internal_parameters["bg"]
            if self.file is None:
                print('[CELL {}: ]'.format(nCell)+'Nucleus concentration: '+str(c_i)+'| Cytosol concentration: '+str(c_o))

            self.cells[nCell].c_o = c_o
            self.cells[nCell].c_i = c_i

            # get concentration ratio as nucleus intensity / cytosol intensity. Divisor is clipped to prevent
            # division by 0.
            self.cells[nCell].internal_parameters["ratio"] = (self.cells[nCell].internal_parameters["nucleus_intensity"] /
                                                    np.maximum(self.cells[nCell].internal_parameters["cytosol_intensity"], 0.01))

        # On self.maskReady, update initial measurement for control
        if self.initMeas:
            self.initMeas = False
            self.cells[self.current_cell].internal_parameters["initial_measurement"] = copy.deepcopy(self.cells[self.current_cell].internal_parameters["nucleus_intensity"])
        
        # Save mask with background = 0
        # Cytosol are all even numbers >= 2
        # Nucleus are all odd numbers >= 2
        self.processed_image = bkg_mask * 1

        for num_cell, cyt_image in enumerate(cell_images[0]):
            self.processed_image[cyt_image[0] > 0] = 5 * (num_cell + 1)

        for num_cell, nuc_image in enumerate(cell_images[1]):
            self.processed_image[nuc_image[0] > 0] = 5 * (num_cell + 1) + 1


    def controller_step(self): 
        """
            This function wraps all the control processing and in the end sets the new mod_image.
            Here we take the concentration values and the controller parameters to obtain the correct LED intensity.

            Keep track of the maximum desired irradiance, which is used to set LED power and derive the DMD pattern.
        """
        max_desired_input = 0

        # Update desired intensity per cell
        for nCell in range(self.cells_ready):

            self.cells[nCell].controller_step()
            
            if max_desired_input < self.cells[nCell].desired_u:
                max_desired_input = self.cells[nCell].desired_u

        # Update LED power and mod_image
        self.set_mask_power(max_desired_input)


    def write_data(self, timeStep, date, fpath=''): 
        """
            Function to export data to file.
            The dat exported is the relative concentration, power, setpoint, and (if needed) controller parameters.
            Here the led_Set is set to ON, as this functions is called when the acquisition starts. Not elegant but
            maintains the modularity of the system.

            Parameters
            ----------
            :param timeStep: (ctime format) time of the measurement
            :param date: (datetime.date format) day of the measurement
            :param fpath: (path, default empty) folder to save data
        """

        # save file name (using legacy self.file)
        if self.file is None:
            file = []
            for i in range(self.cells_ready):
                f = r'/{0}_data_{1}_{2}-{3}_cell{4}.csv'.format(self.file_name,str(date), timeStep[11:13], timeStep[14:16],i)
                file.append(f)
                #Create header
                with open(fpath+f, 'a', newline='') as csvfile:
                    csvwriter = csv.writer(csvfile, delimiter=' ', quoting=csv.QUOTE_MINIMAL)
                    # if 'normalized_' not in self.cells[i].controlled_variable:
                    #     csvwriter.writerow(['Cytosol','Nucleus', 'Setpoint', "Requested_Irradiance", "Applied_irradiance", 'Mask', 'LED_power', "Time", "LQR_feedforward", "LQR_feedback", "Kalman_yhat", "norm_setpoint"])
                # else:
                    csvwriter.writerow(['Cytosol','Nucleus', 'Setpoint','Controlled_variable', "Requested_Irradiance", "Applied_irradiance", 'Mask', 'LED_power', "Time", "LQR_feedforward", "LQR_feedback", "Kalman_yhat", "delay"])
            self.file = file

            # set LED ON. This statement is here because this function is called when the acquisition starts. This way
            # the LED and controller don't start until the acquisition starts.
            if not self.controlled_parameters["led_set"]:
                for cell in self.cells:
                    cell.smart_loop_parameters["counter"] = time.time()
                    cell.reset()                # reset controller
                self.controlled_parameters["led_set"] = True

            #initial area and segmentation - when we press acquire
            self.area_nuc = []
            for i in range(self.cells_ready):
                props_nuc = regionprops(np.array(self.modelCell.getResult()[2*i].squeeze(), dtype=np.uint8))[0]
                self.area_nuc.append(props_nuc.area) # area at first timepoint
                self.cells[i].mask_nuc_filter[0] = self.modelCell.getResult()[2*i]

        # get data in one list
        for i in range(self.cells_ready):
            cell = self.cells[i]
            # if 'normalized_' in cell.controlled_variable: 
            data = [cell.c_o - self.internal_parameters["bg"],cell.c_i - self.internal_parameters["bg"],
                    cell.controlled_parameters["setpoint"],cell.internal_parameters["controlled_variable"], cell.desired_u, cell.controlled_parameters["applied_irradiance"], cell.mask_power, self.led_power, self.cells[i].time_passed, cell.internal_parameters["LQR_feedforward"], cell.internal_parameters["LQR_feedback"], cell.internal_parameters["yhat"], time.time() - self.measurement_time]
            # else:
            #     data = [cell.internal_parameters["cytosol_intensity"],cell.internal_parameters["nucleus_intensity"],
            #             cell.controlled_parameters["setpoint"], cell.desired_u, cell.controlled_parameters["applied_irradiance"], cell.mask_power, self.led_power, self.cells[i].time_passed, cell.internal_parameters["LQR_feedforward"], cell.internal_parameters["LQR_feedback"], cell.internal_parameters["yhat"], cell.internal_parameters["norm_setpoint"]]

            # save in csv
            with open(fpath + self.file[i], 'a', newline='') as csvfile:
                csvwriter = csv.writer(csvfile, delimiter=' ', quoting=csv.QUOTE_MINIMAL)
                csvwriter.writerow(data)

            # print information
            print('cell: ', i,
                ' power: ', cell.mask_power,
                ' setpoint: ', cell.controlled_parameters["setpoint"],
                ' control: ', cell.internal_parameters["controlled_variable"],)
            
            # if i==0:
            #     # gv.plot_manager.add_data_point(time.time(), cell.controlled_parameters["setpoint"], 'primary')
            #     gv.plot_manager.add_data_point(time.time(), cell.internal_parameters[cell.controlled_parameters["controlled_variable"]], 'primary')
            #     gv.plot_manager.add_data_point(time.time(), cell.mask_power, 'secondary')
    def set_parameters(self, queue_dict):
        """
            This function takes a dictionary containing the changed parameter values.
            It assigns those to the entries in controlled parameters with the same key.

            Parameters
            ----------
            :param queue_dict: (dictionary) parameetr values to change
        """

        # iterate queue and try to change the parameter.
        for control in queue_dict:
            try:

                # get parameter to change from parameter_controls. if it exists, change the controlled_parameters'
                # parameter and print
                # note: parameter_controls has as value the keys of the controlled_parameters dictionary!
                parameter = self.parameter_controls[control]
                if parameter is not None:
                    self.controlled_parameters[parameter] = queue_dict[control]
                    print(control, "event set", parameter, "to", self.controlled_parameters[parameter])
            except:
                pass

    def reset(self):
        """
            Reset every cell controller at the end of the free-motion period.

            During free motion the light is forced off while the loop keeps running, so each
            PID integrates an error it was never allowed to act on. Starting closed-loop
            control with that windup would produce a large spurious first command. The
            setpoint clock is restarted too, so the setpoint schedule is measured from the
            moment control actually begins rather than from model construction.
        """

        for cell in self.cells:
            cell.reset()
            cell.controlled_parameters["applied_irradiance"] = 0.0
            cell.desired_u = 0
            cell.smart_loop_parameters["counter"] = time.time()

        self.e_array = []
        print('[LEXY] Controllers reset: closed-loop control starts now.')

    def get_segmentation(self,cam_image):
        '''
        Get segmentation from SAM and apply time filter
        '''
        #segment cells in image
        if self.modelCell.getRegions().shape[0] > 0:
            self.maskReady = True

            x = self.modelCell.getRegions()
            self.modelCell.setImage(image=cam_image[np.newaxis])
            self.modelCell.run()

            #get all segmentations
            allRes = self.modelCell.getResult()
            masks_cell = []
            masks_nucleus = []

            #iterate for every cell
            for i in range(len(allRes)//2):

                #get cytosol segmentation
                masks_cell.append(self.modelCell.getResult()[2*i+1])

                if not np.isnan(self.area_nuc).all():

                    #get new nucleus segmentation to compare with previous frame
                    self.cells[i].mask_nuc_filter[1] = self.modelCell.getResult()[2*i]
                    props_nuc = regionprops(np.array(self.cells[i].mask_nuc_filter[1].squeeze(), dtype=np.uint8))[0]
                    intersection_nuc = np.sum(self.cells[i].mask_nuc_filter[0] * self.cells[i].mask_nuc_filter[1], axis=None) / props_nuc.area

                    #conditions to use last frame
                    cond1 = np.abs(np.log(props_nuc.area/self.area_nuc[i])/np.log(1.2))<1
                    cond2 = intersection_nuc > 0.85
                    cond3 = functions.circularity(props_nuc.area, props_nuc.perimeter) > 0.85
                    
                    #get nucleus segmentation
                    if cond1 and cond2 and cond3:
                        self.cells[i].mask_nuc_filter[0] = self.cells[i].mask_nuc_filter[1]
                        masks_nucleus.append(np.int32(self.cells[i].mask_nuc_filter[1]))
                    else:
                        masks_nucleus.append(np.int32(self.cells[i].mask_nuc_filter[0]))
                        # print('Using previous frame at cell {}'.format(i))
                else:
                    masks_nucleus.append(self.modelCell.getResult()[2*i])
        else:
            masks_nucleus = [np.zeros_like(cam_image)]
            masks_cell = [np.zeros_like(cam_image)]

        return masks_cell,masks_nucleus

    def set_mask_power(self, irradiance):
        """
            Function to update the LED power and mask for each individual cell. Takes the maximum desired irradiance to compute the LED power.
            The mask is created by setting the nucleus area to the desired power value (0-255).

            There are two independent ways to set the delivered irradiance, and they have
            different jobs:

              LED power       (0-100 OPTO, 0-1000 PEX) carries the ABSOLUTE level. It is
                              derived from the calibration curve of the OD filter in use.
              mask greyscale  (0-255) carries only the RELATIVE difference BETWEEN regions.

            With a single cell there is nothing to differentiate, so its mask stays at 255
            and the LED alone sets the dose. Greyscale below 255 appears only when regions
            need different intensities - several LEXY cells, or a gradient - and then the
            brightest region is still 255 while the others are scaled against it.

            Because the mask is a ratio BETWEEN regions, it is computed directly from the
            ratio of desired irradiances. The modulator attenuates irradiance linearly, so
            an irradiance ratio is the correct quantity; the previous code used a ratio of
            LED POWERS, which is not equivalent because power maps to irradiance through a
            non-linear calibration.

            Parameters
            ----------
            :param irradiance: (float) maximum desired irradiance in mW/cm2 of all cells
        """
        mod_image = np.zeros(self.mask_nucleus[0].shape)

        # LED power for the most demanding cell. The hardware takes whole units, so this is
        # rounded; the resulting quantisation is what OD filters are chosen to manage.
        exact_power = self.calibration.irradiance_to_power(irradiance)
        self.led_power = int(round(exact_power))

        # Below the smallest LED step there is no way to deliver the requested dose: the
        # light simply stays off. This is an OD filter choice, not something to paper over
        # in software, so say exactly what happened and what to change.
        if irradiance > 0 and self.led_power <= 0:
            print('WARNING: {0:.3f} mW/cm2 needs LED power {1:.4f}, below the smallest step of '
                  'this setup at OD {2}. No light will be delivered - use a WEAKER OD filter '
                  '(or a higher setpoint) to bring the required power above 1.'.format(
                      irradiance, exact_power, self.ODfit))

        # report what the quantised LED power actually delivers, so a coarse OD choice is
        # visible in the log instead of silently shifting the dose
        delivered = self.calibration.power_to_irradiance(self.led_power)
        print(f'Irradiance requested {irradiance:.3f} mW/cm2, LED power {self.led_power} '
              f'(exact {exact_power:.4f}) -> delivers {delivered:.3f} mW/cm2 at mask 255')

        for nCell in range(self.cells_ready):

            u = self.cells[nCell].desired_u
            if np.isnan(u) or u < 0:
                u = 0.0

            # Relative to the most demanding cell: the brightest region is 255 by
            # construction, and a single cell is therefore always 255.
            if irradiance > 0:
                v = int(round(255 * u / irradiance))
            else:
                v = 0
            v = int(np.clip(v, self.internal_parameters["min_led_power"], self.internal_parameters["max_led_power"]))

            self.cells[nCell].mask_power = v

            # convert back to irradiance and store in the cell subclass, so mismatch from desired irradiance is accounted for in controller.
            # This reflects the LED quantisation back to the controller, which the
            # anti-windup back-calculation needs in order to see what was really applied.
            self.cells[nCell].controlled_parameters["applied_irradiance"] = (
                self.calibration.power_to_irradiance(self.led_power) * v / 255.0)

            # Set a circular mask for the nucleus to the 0-255 range (if illuminate_nucleus is True)
            if self.illuminate_nucleus:
                if self.illuminate_disk:    #XXX testing making a circle instead of mask
                    m = moments(np.int32(self.cells[nCell].internal_parameters["nucleus"])==1)
                    cc = [0,0]
                    if m[0,0] !=0:
                        cc = np.array([int(m[1,0]/m[0,0]), int(m[0,1]/m[0,0])])
                    xx, yy = np.mgrid[:self.processed_image.shape[0],:self.processed_image.shape[1]]
                    circle = (xx-cc[0])**2 + (yy-cc[1])**2
                    mod_image += (circle < (self.hh_n*0.55)**2)*v
                else:
                    mod_image += (self.cells[nCell].internal_parameters["nucleus"])*v #XXX
            else:
                #XXX This seems like an error, this only works when controlling a single cell (i.e. not scaled by u)
                mod_image = np.ones(self.mask_cell[nCell].shape)*255
                mod_image[0,0]=0

        #Modulator contract: uint8 in [0,255]. Saturate rather than let overlapping nuclei
        #wrap around (a bare .astype('uint8') turns a summed 300 into 44, i.e. a bright
        #overlap would become nearly dark).
        self.mod_image = functions.to_modulator_uint8(mod_image)

class calibration():
    """
    LED power <-> irradiance (mW/cm2) of the optogenetic light, based on polynomial fits per
    attenuation (OD). The fits are the led_calibration of the microscope profile in
    configs/microscopes.json: {"max_power": range of the fit (e.g. 100 in OPTO, 1000 in PEX),
    "fits": {"<OD>": polynomial coefficients, highest power first}}.
    """
    def __init__(self, led_calibration, OD, microscope=None):
        self.microscope = microscope
        self.ODfit = OD

        if not isinstance(led_calibration, dict) or "max_power" not in led_calibration:
            raise ValueError(
                "Microscope profile '{0}' has no usable led_calibration in {1}. LEXY_SAM needs it "
                "to convert irradiance into LED power: add {{\"max_power\": ..., \"fits\": {{\"<OD>\": "
                "[coefficients]}}}}, or the key of a profile whose calibration to reuse.".format(
                    microscope, microscopes.PROFILES_FILE))

        self.max_power = led_calibration["max_power"]  # Range of the fit

        # fit measured with this attenuation, matched by value (0 matches "0.0")
        coefficients = None
        for od, coeffs in (led_calibration.get("fits") or {}).items():
            if abs(float(od) - float(self.ODfit)) < 1e-9:
                coefficients = coeffs
                break

        if coefficients is not None:
            self.p1 = np.poly1d(coefficients)
        else:
            self.p1 = np.poly1d([self.ODfit,  0.00000000e+00])                 #XXX Scaling by OD doesn't really make sense 
            print("Warning: No calibration for this OD value. Using heuristic correction.")

        self.max_irradiance = self.p1(self.max_power)  # Maximum irradiance for the fit
    

    def power_to_irradiance(self, power):
        """
        Parameters:
            power: (float) LED power (0 to max_power of the calibration)

        Returns:
            irradiance: (float) irradiance in mW/cm2
        """

        if power > self.max_power:
            return self.max_irradiance
        
        return self.p1(power)
    
    def irradiance_to_power(self, irradiance):
        """
        Parameters:
            irradiance: (float) irradiance in mW/cm2

        Returns:
            power: (float) LED power (0 to max_power of the calibration)            
        """

        if irradiance > self.max_irradiance:
            # If irradiance is above the maximum, return the maximum power
            return self.max_power

        try:
            inverse = (self.p1 - irradiance).roots
            res = inverse[inverse.imag==0]
            uu = res[res>=0][0].real
        except:
            uu = irradiance / self.ODfit

        return uu
