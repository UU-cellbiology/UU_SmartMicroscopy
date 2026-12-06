import numpy as np
import scipy as sp


def normalization(num_cells, length):
    return [[[0, 1000]] for _ in range(num_cells)]

def normalization_nuc(num_cells, length):
    return [[[0, -1000]] for _ in range(num_cells)]

def characterization(num_cells, length):
    setpoints = []
    length = length // 2

    for i in range(num_cells):
        # Generate a random list of irradiance values
        # The first 10 values are fixed to 0, the next 400 are random, and the last 10 are fixed to 10

        rng = np.random.default_rng(i)

        rnd_list = [*(np.zeros(2)).tolist(),                          # Initial section keep 0 to identify initial intensity
                    *(((np.exp( rng.uniform(0, np.log(7), size=length-12)  ) -2) * np.repeat((rng.uniform(size=length) > 0.5), 2)[:length-12]).flatten()).tolist(), # Random input
                    *(100 * np.ones(10)).tolist()]                           # Final section keep high for minimum intensity
        # Subtract 2 from time to deal with inconsistent/early model call
        setpoints.append([(30 * i - 2, irradiance) for i, irradiance in enumerate(rnd_list)])

    return setpoints

def standard_curve(num_cells, length):

    return [[[0.0*60-2,0.5],[20.0*60-2, 0.8],[40.0 * 60 -2, 0.2],[60.0 * 60 -2, 0.4]] for _ in range(num_cells)]

def standard_curve_alt(num_cells, length):
    r0 = [[-1 + i * 15, 1] for i in range(5)]
    t0 = len(r0) * 15

    return [[*r0, [t0+0.0*60-2,0.7],[t0+ 20.0*60-2, 0.85],[t0+40.0 * 60 -2, 0.5],[t0+60.0 * 60 -2, 0.6]] for _ in range(num_cells)]

def chirp(num_cells, length):
    t = np.arange(0, length) * 15
    chirp_signal = sp.signal.chirp(t, f0=5e-4, t1=t[-1], f1=1.2e-3, method='linear') / 5 + 0.65

    return [list(zip((t-1).tolist(), chirp_signal.tolist())) for _ in range(num_cells)]


def process_noise_characterization(num_cells, length):

    steps = 6
    step_length = length // steps

    u_steps = np.array([0, *np.logspace(0, np.log10(30), 5)])
    u = np.repeat(u_steps, step_length).flatten()

    return [[(15 * i -2, irradiance) for i, irradiance in enumerate(u)] for _ in range(num_cells)]