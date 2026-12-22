"""Reproduce the computations behind the Account: python papers/account/reproduce.py [--quick] [CHECK ...]"""
import sys
from bmcrit.check import main

CHECKS = ['moment', 'quality']

if __name__ == '__main__':
    args = sys.argv[1:]
    sys.exit(main(args if [a for a in args if a != '--quick'] else args + CHECKS))
