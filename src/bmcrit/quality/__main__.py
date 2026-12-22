import os, sys, json
from . import window, opening

os.makedirs(sys.argv[1], exist_ok=True)
for name, mod in (('window', window), ('opening', opening)):
    json.dump(mod.run(), open(os.path.join(sys.argv[1], name + '.json'), 'w'), indent=1, default=float)
