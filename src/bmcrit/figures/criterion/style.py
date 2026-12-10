"""Shared visual language for every figure: region one color, environment another, frozen atoms hatched,
averaged atoms faded, the band the same gray shading on every span axis."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
REGION = '#257de0'; ENV = '#f47230'; AQUA = '#00b894'; INK = '#191919'; INK2 = '#666666'; BAND = '#d9d9d9'
VIOLET = '#6a4ce2'; RED = '#ec4647'
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans', 'savefig.dpi': 600, 'axes.titlesize': 8, 'legend.frameon': False})
