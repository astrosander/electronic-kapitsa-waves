#!/usr/bin/env python3
"""
Simple runner script for the mu time-averaged analysis.
This script can be run from any directory.
"""

import sys
import os

# Add the mass injection directory to the path
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)

# Change to the mass injection directory
os.chdir(HERE)

# Now import and run the analysis
exec(open('plot_mu_time_averaged.py').read())
