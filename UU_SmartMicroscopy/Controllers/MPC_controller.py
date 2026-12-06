import numpy as np
import do_mpc
import casadi


def create_mpc_model(f, h, state_dim, input_dim, dt = None, dist=False, setup=True, eq_est=False):
        """
        Create model formulation from given system dynamics for do-mpc MPC controller.

        Parameters
        ----------
        f : function, state transition function
        h : function, measurement function
        state_dim : int, dimension of the state vector
        input_dim : int, dimension of the input vector
        dt : float, optional (otherwise continuous time model)
        setup : bool, optional run model setup
        """

        if dt is None:
                model = do_mpc.model.Model("continuous")
        else:
                model = do_mpc.model.Model("discrete")

        # Define model variables
        x = model.set_variable(var_type='_x', var_name="state", shape=(state_dim, 1))
        u = model.set_variable(var_type='_u', var_name="input", shape=(input_dim, 1))
        # u_ss = model.set_variable(var_type='_u', var_name="ss_input", shape=(input_dim, 1))
        # x_ss = model.set_variable(var_type='_u', var_name="ss_state", shape=(state_dim, 1))

        ref = model.set_variable(var_type='_tvp', var_name="reference", shape=(1, 1))
        

        if dist:
            model.set_variable(var_type="_tvp", var_name="disturbance", shape=(1,1))

        if eq_est:
            model.set_variable(var_type="_tvp", var_name="equilibrium", shape=(1,1))

        # Model equations
        x_next = f(x, u)
        y = h(x)
        model.set_expression('y', y)

        model.set_rhs('state', x_next, process_noise=True)
        model.set_meas('measurement', y, meas_noise=True)

        if setup: model.setup()

        return model

def setup_do_mpc_tracking(model, dt, prediction_horizon = 10, input_bounds = [-np.inf, np.inf],
                        input_offset=0.0, Q = 1.0, R = 1.0, input_derivative_cost = 0.0, verbose = False, setup=True):

        mpc = do_mpc.controller.MPC(model)
        setup_mpc = {
                "n_horizon": prediction_horizon,
                "t_step": dt,
                'store_full_solution': False,
        }
        mpc.set_param(**setup_mpc)

        # If model was set up with a disturbance configured:
        if "disturbance" in model.tvp.keys():
            dist = model.tvp["disturbance"]
        else:
            dist = 0

        if "equilibrium" in model.tvp.keys():
            u_ss = model.tvp["equilibrium"]
        else:
            u_ss = 0


        # State evolution cost
        lterm = ((model.aux["y"] + dist - model.tvp["reference"]) * Q * (model.aux["y"] + dist - model.tvp["reference"]) +
                 (model.u["input"] + input_offset - u_ss) * R * (model.u["input"] + input_offset - u_ss))

        # Terminal penalty
        mterm = (model.aux["y"] + dist - model.tvp["reference"]) * (model.aux["y"] + dist - model.tvp["reference"])

        mpc.set_objective(lterm=lterm, mterm=mterm)

        mpc.bounds['lower', '_u', 'input'] = input_bounds[0]
        mpc.bounds['upper', '_u', 'input'] = input_bounds[1]
        mpc.set_rterm(input=input_derivative_cost)
        
        # Dummy function for reference tracking
        tvp_template = mpc.get_tvp_template()
        mpc.set_tvp_fun(lambda t_now: tvp_template)

        if not verbose: mpc.settings.supress_ipopt_output()

        if setup: mpc.setup()
        return mpc, tvp_template
