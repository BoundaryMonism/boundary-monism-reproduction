"""Reproduce the criterion paper's results: python papers/criterion/reproduce.py [--quick] [CHECK ...]"""
import sys
from bmcrit.check import main

CHECKS = ['parameters', 'textbook', 'holders', 'designed', 'grain', 'toggle', 'two_objects', 'disjointness', 'regulator', 'two_setters',
          'redundancy', 'ports', 'blankets', 'numerics', 'figures', 'clauses', 'settling', 'pcca', 'port_clocks',
          'conserved']

if __name__ == '__main__':
    args = sys.argv[1:]
    sys.exit(main(args if [a for a in args if a != '--quick'] else args + CHECKS))
