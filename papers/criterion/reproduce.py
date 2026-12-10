"""Reproduce the criterion paper's checked results: python papers/criterion/reproduce.py [textbook] [regulator]"""
import sys
from bmcrit.check import main

sys.exit(main(sys.argv[1:] or ['textbook', 'regulator']))
