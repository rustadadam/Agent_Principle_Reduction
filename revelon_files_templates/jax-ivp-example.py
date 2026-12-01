from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp

# This class will allow us to use a jax differentiable IVP model
from pyrelevon.autodiff.jax_ivp_structure import JaxIVPStructure
from pyrelevon.api.structure_ivp.solver_factory import make_ivp_solver

########################### Relevon model interface ############################
# These attributes link the model to parameter/stat-config files. Relevon needs
# parameter_names or n_params; kwargs and parameter_transforms are optional.
parameter_names = ["k1", 
                   "k2", 
                   "k3", 
                   "k4", 
                   "k5", 
                   "k6", 
                   "k7", 
                   "k8", 
                   "k9", 
                   "k10", 
                   "C_0"]

n_params = len(parameter_names)
kwargs = dict(autodiff="jax")
parameter_transforms = ["log"] * n_params
################################################################################

###################### JaxIVPStructure Required Functions ######################
# JaxIVPStructure is for modeling standard ODEs with an initial condition.
# This is the example I shared in class, modeling a 6 compartment mamillary 
# network model, with a central compartment and 5 peripheral compartments.

# ic_record(), rhs_record(), and obs_record() are combined into a predictive 
# model.

def ic_record(theta, record):
    """
    Sets the initial condition of the system. This may use parameters or 
    data stored in record in the statistical_configuration file, so its 
    inputs are theta (parameters) and record, where record comes from the 
    corresponding statistical_configuration file.
    
    Arguments:
        theta(array of shape (n_params,)): Log values read from the 
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this 
            pharmaceutical example, that may be known, not fit, parameters 
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the initial condition of the system
    """
    # Note I am storing log parameters, so I exponentiate when I unpack
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)

    return jnp.array([
        C_0,   # C
        0.0,   # p1
        0.0,   # p2
        0.0,   # p3
        0.0,   # p4
        0.0,   # p5
    ])

def rhs_record(t, x, theta, record):
    """
    Returns the derivative dx/dt at time t; the solver does the stepping. 
    This is very similar to an ode() function to be used with 
    scipy.integrate.solve_ivp(). It's the right hand side of the continuous 
    ODE formulation.
    
    Arguments:
        t(float): Time t
        x(array of shape (6,)): State (x) at time t
        theta(array of shape (n_params,)): Log values read from the 
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this 
            pharmaceutical example, that may be known, not fit, parameters 
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the derivative of x at time t
    """
    C, P1, P2, P3, P4, P5 = x
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)

    return jnp.array([
        -(k1 + k3 + k5 + k7 + k9) * C + k2 * P1 + k4 * P2 + k6 * P3 + k8 * P4 + k10 * P5,
        -k2 * P1 + k1 * C,
        -k4 * P2 + k3 * C,
        -k6 * P3 + k5 * C,
        -k8 * P4 + k7 * C,
        -k10 * P5 + k9 * C
    ])

def obs_record(t, x, theta, record):
    """
    Observation function--returns some function of the state x, the observable 
    output of the system. This is called on the timepoints listed in record to 
    give the prediction.
    
    Arguments:
        t(float): Time t
        x(array of shape (6,)): State (x) at time t
        theta(array of shape (n_params,)): Log values read from the 
            corresponding parameter file
        record(dict): Dictionary of prediction-relevant values. For this 
            pharmaceutical example, that may be known, not fit, parameters 
            like patient weight, dosage amount, etc.

    Returns: jax.Array of shape (6,), the system observation at time t
    """
    C, P1, P2, P3, P4, P5 = x
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, C_0 = jnp.exp(theta)

    return jnp.array([
        C, P1, P2, P3, P4, P5
    ])

################################################################################

################################# Relevon hook #################################
# predict_record is the only prediction callable the backend for relevon 
# calls. It is an object assembled from ic_record(), rhs_record(), obs_record().
# Make sure jit=True

# There are two options for setting the solver.
# 1. Set it directly from available solvers: scipy, scipy-auto, 
# scipy-stiff, scikits. scikits is a great default.
predict_record = JaxIVPStructure(
    ic_record, rhs_record, obs_record,
    solver="scikits", jit=True
)

# 2. Create a custom solver with make_ivp_solver(), which allows for more 
# methods. scipy: RK23, DOP853, BDF; scikits: cvodes, dopri5, dop853
# A custom solver also allows for different atol / rtol settings.

solver = make_ivp_solver("scipy", method="BDF", rtol=1e-8, atol=1e-10)

predict_record = JaxIVPStructure(
    ic_record, rhs_record, obs_record,
    solver=solver, jit=True
)

################################################################################