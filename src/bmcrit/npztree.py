"""Nested dicts of arrays stored as one .npz: keys are the dict paths joined by '/'. Used in place of pickles for
stored propagation curves."""
import numpy as np


def save_tree(tree, path):
    flat = {}

    def walk(o, p):
        if isinstance(o, dict):
            if not o: flat[p + '/__empty__'] = np.zeros(0)
            for k, v in o.items():
                assert '/' not in str(k), k
                walk(v, (p + '/' if p else '') + str(k))
        else:
            flat[p] = np.asarray(o)
    walk(tree, '')
    np.savez_compressed(path, **flat)


def load_tree(path):
    z = np.load(path, allow_pickle=False); out = {}
    for k in z.files:
        parts = k.split('/'); d = out
        for p in parts[:-1]: d = d.setdefault(p, {})
        if parts[-1] != '__empty__': d[parts[-1]] = z[k]
    return out
