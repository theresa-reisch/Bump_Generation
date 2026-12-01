import numpy as np
from scipy import stats, special

def gaussian(x, mean, width, parameters=None, seed=None):
    """
    Creates a normal (area 1) Gaussian with a given mean and width
    mean - bin number
    width - number of bins
    """
    return stats.norm.pdf(x, loc=mean, scale=width)

def crystal_ball(x, mean, width, parameters=None, seed=None):
    """
    Creates a Crystal Ball function with a given mean and width
    mean - bin number
    width - number of bins
    parameters - dictionary with keys "beta" and "m"
    """
    if parameters is None:
        print("Error: Crystal Ball parameters not provided. Need [beta, m].")

    beta = parameters["beta"]
    m = parameters["m"]

    return stats.crystalball.pdf(x, beta=beta, m=m, loc=mean, scale=width)

def voigt(x, mean, width, parameters=None, seed=None):
    """ Creates a Voigt profile with a given mean and width
    mean - bin number
    width - number of bins
    parameters - dictionary with key "gamma"
    """
    
    if parameters is None:
        print("Error: Voigt profile parameters not provided. Need [gamma].")
        
    gamma = parameters["gamma"]

    return special.voigt_profile(x-mean, width, gamma)
