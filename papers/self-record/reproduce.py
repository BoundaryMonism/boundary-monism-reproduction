"""Reproduce the self-record paper's results: python papers/self-record/reproduce.py [--quick] [CHECK ...]"""
import sys
from bmcrit.check import main

CHECKS = ['parameters', 'regulator_conditions', 'regulator', 'two_setters', 'ports', 'herce', 'designs', 'active_inference', 'figures', 'port_clocks']

if __name__ == '__main__':
    args = sys.argv[1:]
    sys.exit(main(args if [a for a in args if a != '--quick'] else args + CHECKS))
