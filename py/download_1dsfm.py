import glob
import os
import subprocess
import tempfile

import networkx as nx
import pandas as pd

"""
Download Computer Vision problem files.
Decompress. Parse silly formats.
Extract connectivity info. Save in GML format.

Run from the repo root (as the other download scripts are):
> python py/download_1dsfm.py

Writes every 1DSfM landmark to graphFiles/CV_<name>.gml. The paper uses two of
them, CV_Ellis_Island and CV_Roman_Forum, but the source is a single 642MB
tarball, so the others come along at no extra download cost.
"""

tgz_url = 'http://landmark.cs.cornell.edu/projects/1dsfm/datasets.tar.gz'
with tempfile.TemporaryDirectory() as tmpdirname:
    local_tgz_file = os.path.join(tmpdirname, 'datasets.tar.gz')

    print('==> Downloading 1dsfm data files (642MB)')
    cmd = ['wget', '-O', local_tgz_file, tgz_url]
    subprocess.run(cmd)
    if os.path.isfile(local_tgz_file):
        print('  SUCCESS.')

    print('==> Uncompressing data')
    cmd = ['tar', 'zxvf', local_tgz_file, '-C', tmpdirname]
    subprocess.run(cmd, stdout=None)

    print('==> Extracting graphs')
    os.makedirs('graphFiles', exist_ok=True)
    search_pattern = os.path.join(tmpdirname, 
        'home/wilsonkl/projects/SfM_Init/datasets/*')
    for k, dataset_dir in enumerate(glob.glob(search_pattern)):
        
        dataset_name = os.path.basename(dataset_dir)
        EGs_file = os.path.join(dataset_dir, 'EGs.txt')
        if not os.path.isfile(EGs_file):
            print('  ERROR: file does not exist: ', EGs_file)
            continue

        print(f'  {k}. \t', dataset_name)

        # We want to make a graph out of the first two columns
        df = pd.read_csv(EGs_file, delimiter=' ', header=None)
        G = nx.Graph()
        for (x,y) in zip(df[0], df[1]):
            G.add_edge(x, y)

        # save this graph
        G.name = dataset_name
        graph_file = os.path.join('graphFiles', 
            'CV_' + dataset_name + '.gml')
        nx.write_gml(G, graph_file)
        
