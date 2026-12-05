"""Datasets the comparison tables report on, and the shared graph statistics."""

import os

# NOTE: 'Add Health' was dropped from the SGF group. SGF evaluates on the
# National Longitudinal Study of Adolescent to Adult Health (first wave, 16
# per-school networks), which requires a data use agreement and cannot be
# scripted -- see py/download_sgf_graphs.py. The public stand-in is KONECT's
# combined moreno_health, which this table ALREADY carries as 'Health', so an
# 'Add Health' row would either duplicate one source under two names or sit
# permanently blank.
dataset_groupings = [
    ['Airport', 'Email', 'Health', 'Euro Road', 'Grid 900', 'Wiki'], # Shine and Kempe
    ['Facebook', 'Girvan', 'Lancichinetti'], # SGF
    ['CV_Ellis_Island', 'CV_Roman_Forum'] # computer vision graphs. Choose these later.
]

datasets = [
    {'Name' : 'Airport',
     'Filename' : './graphFiles/Airport.gml'},
    {'Name' : 'Email',
     'Filename' : './graphFiles/Email.gml'},
    {'Name' : 'Health',
     'Filename' : './graphFiles/Health.gml'},
    {'Name' : 'Facebook',
     'Filename' : './graphFiles/Facebook.gml'},
    {'Name' : 'Euro Road',
     'Filename' : './graphFiles/EuroRoad.gml'},
    {'Name' : 'Grid 900',
     'Filename' : './graphFiles/Grid_900.gml'},
    {'Name' : 'Wiki',
     'Filename' : './graphFiles/Wiki.gml'},
    {'Name' : 'Girvan',
     'Filename' : './graphFiles/Girvan.gml'},
    {'Name' : 'Lancichinetti',
     'Filename' : './graphFiles/Lancichinetti.gml'},
    {'Name' : 'CV_Ellis_Island',
     'Filename' : './graphFiles/CV_Ellis_Island.gml'},
    {'Name' : 'CV_Roman_Forum',
     'Filename' : './graphFiles/CV_Roman_Forum.gml'},
]

# Graph statistics (|V|, |E|, lambda_2) are read by BOTH tables -- Table 1 for
# the lambda_2 column, Table 3 for the graph-size columns -- so they live at the
# top level of experiments/ rather than inside either table's output directory.
# (They previously sat in Table 1's directory, which made Table 3 depend on
# Table 1's experiment having been run.)
experiments_root = './experiments'
graph_stats_json = os.path.join(experiments_root, 'graph_stats.json')
