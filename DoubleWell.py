from random import randint
import numpy as np
import vegas
import matplotlib.pyplot as plt
from numba import njit
import scipy.optimize
import scipy.stats
import seaborn as sns
from FeynmanPaths import propagator, phi_squared, Z



#INITIAL VALUES
x_0 = 0
tau = 5
x = 0
N = 12
m = 1
k = 100 #number of paths generated
bound = 5
G_bound = 5
Z_bound = 5
l = 80  #number of points plotted 
b = 1   #scaling factor of potential well
a = 1   #midpoints of potential well



def V(x):
    return b*((x**2 - a**2)**2)




Z_double, Z_double_err = Z(N, m, tau, V, G_bound, Z_bound) 

G_double = propagator(N, m, 1, 1, tau, V, bound).mean
Feynman_1 = phi_squared(G_double, Z_double)



def feynman_phi_squared_plot(l):  #l = number of points to evaluate

    xval = np.linspace(-2, 2, l)
    Gs = np.empty(l)
    G_errors = np.empty(l)
    Z = Z_double
    Z_err = Z_double_err

    for i, x in enumerate(xval):

        r = propagator(N, m, x, x, tau, V, bound)

        Gs[i] = r.mean
        G_errors[i] = r.sdev

    yval = phi_squared(Gs, Z)
    y_err = yval*np.sqrt(((G_errors/Gs)**2) + ((Z_err/Z)**2))
    dx = xval[1] - xval[0]

    return xval, yval, y_err, dx


xval_feynman_double, yval_feynman_double, y_err_feynman_double, dx = feynman_phi_squared_plot(l)


fig, (ax, ax_res) = plt.subplots(
    2, 1, sharex=True, figsize=(6, 5),
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
)

ax.bar(xval_feynman_double, yval_feynman_double, width = dx , yerr = y_err_feynman_double, color = 'b', label = 'Feynman Vegas', alpha = 0.6)

plt.show()