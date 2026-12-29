"""Writes game/assets/list.json, the names of the models that exist. Run after adding or removing one."""
import json, glob, os
A = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/assets'; L = sorted(os.path.basename(f)[:-4] for f in glob.glob(A + '/*.glb')); json.dump(L, open(A + '/list.json', 'w')); print(len(L), 'models')
