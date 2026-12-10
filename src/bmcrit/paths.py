"""Locating the repository's stored outputs.

The package is installed from the repository, and the stored outputs stay in the repository's outputs/ folder. The root
is taken from BMCRIT_ROOT if set, else found by walking up from the working directory, else from the package's own
location (an editable install)."""
import os


def _is_root(d):
    return os.path.isdir(os.path.join(d, 'outputs')) and os.path.isfile(os.path.join(d, 'pyproject.toml'))


def root():
    env = os.environ.get('BMCRIT_ROOT')
    if env: return os.path.abspath(env)
    d = os.getcwd()
    while True:
        if _is_root(d): return d
        up = os.path.dirname(d)
        if up == d: break
        d = up
    d = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if _is_root(d): return d
    raise FileNotFoundError('repository root not found: run from inside the repository or set BMCRIT_ROOT')


def outputs(*parts):
    return os.path.join(root(), 'outputs', *parts)


def run_dir(name):
    """Where a model's driver writes fresh run outputs: BMCRIT_RUN_DIR/name if set, else runs/name in the repository
    (untracked), else ~/.cache/bmcrit/runs/name. Created on first write by the caller."""
    env = os.environ.get('BMCRIT_RUN_DIR')
    if env: return os.path.join(os.path.abspath(env), name)
    try: return os.path.join(root(), 'runs', name)
    except FileNotFoundError: return os.path.join(os.path.expanduser('~'), '.cache', 'bmcrit', 'runs', name)
