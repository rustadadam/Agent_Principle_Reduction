from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp

parameter_names = [
    "theta0",
    "theta1",
    "theta2"
]
n_params = len(parameter_names)

kwargs = dict(autodiff="jax")

def helper_function(record):
    """You can define a helper function and use it in predict_record() if you like"""
    return NotImplementedError


def predict_record(params, record):
    """Return model prediction for a single record.

    Args:
        params: 1-D array of parameter values (length n_params).
        record: dict with the fields defined in your statistical configuration.

    Returns:
        Scalar or array prediction comparable to record["y_obs"].
    """

    # Unpack params
    theta0, theta1, theta2 = params

    # Unpack record, which can have all kinds of stuff
    # record is a dict with whatever independent variables there are:
    # a time array, or controls, or dosage, or initial state, whatever
 
    t = record["t"]                 # Time points to predict at
    U = record["U"]                 # A control array, if needed
    initial = record["initial"]      # An initial state

    # Define your model

    # Maybe it's something pretty simple that you can apply to all t at once
    preds = theta0 * jnp.exp(theta1 * t) - jnp.sin(theta2 * t)
    # return preds

    # Maybe it's iterative
    x = jnp.zeros_like(U)
    x[0] = initial
    for i in range(len(x) - 2):
        x[i+1] = theta0 * x[i] + theta1*jnp.sin(t[i]) + theta2 * U[i]

    # return x

    raise NotImplementedError