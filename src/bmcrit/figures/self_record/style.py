"""Shared visual language: the self-record is violet in every figure; the record and body ink; the thing's region
blue; the subject's region violet outline; controls in fixed colors across figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
SELF = '#6a4ce2'      # self-record, everywhere
REGION = '#257de0'    # the thing's region
ENV = '#f47230'
INK = '#191919'; INK2 = '#666666'; BAND = '#e3e3e3'; RED = '#d43d3e'; AQUA = '#00a383'; GOLD = '#c99000'
CASES = {  # one color per case, shared by Figures 2 and 3
    'regulator': SELF, 'oracle variant': '#8c8c8c', 'reversed variant': RED,
    'reversed error-size variant': '#f08a3c', 'error-size variant': AQUA}
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Sans', 'savefig.dpi': 400, 'axes.titlesize': 8.5, 'legend.frameon': False})
