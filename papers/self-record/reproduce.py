"""Reproduce the self-record paper's checked results: python papers/self-record/reproduce.py [two_setters] [herce]"""
import sys
from bmcrit.check import main

sys.exit(main(sys.argv[1:] or ['two_setters', 'herce']))
