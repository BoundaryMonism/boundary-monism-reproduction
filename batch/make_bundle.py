"""Build an AWS Batch bundle from one commit of this repository.

    python batch/make_bundle.py COMMIT [OUTDIR]

Writes OUTDIR/bundle.tgz (default OUTDIR: runs/bundle-<short hash>) holding `git archive COMMIT` under the prefix
bmcrit/, and OUTDIR/manifest.json recording the full commit hash, whether the working tree differed from it, the file
count and the bundle's SHA-256. The bundle holds the package, the stored outputs and requirements.txt at that commit
and nothing else, so a Batch job runs exactly the committed code.

The runner extracts the bundle, installs BM_REQS, runs BM_SETUP once from BM_WORKDIR and then the command per arm. For
criterion units the settings are:

    BM_WORKDIR  bmcrit
    BM_REQS     bmcrit/requirements.txt
    BM_SETUP    pip install --no-deps .
    BM_CMD      python -m bmcrit.units {arm} {out}
    BM_DONE     {arm_}.json

with one unit (FAMILY:ARM:REGION) per arm line. Units checkpoint every law under {out}/ckpt/, so a reclaimed spot
child resumes where it stopped once the runner has pulled out/ back from S3."""
import sys, os, json, subprocess, hashlib, time


def git(*a, cwd):
    return subprocess.check_output(['git'] + list(a), cwd=cwd).decode().strip()


def main():
    here = os.path.dirname(os.path.abspath(__file__)); repo = git('rev-parse', '--show-toplevel', cwd=here)
    commit = git('rev-parse', '--verify', sys.argv[1] + '^{commit}', cwd=repo)
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(repo, 'runs', 'bundle-' + commit[:12])
    os.makedirs(out, exist_ok=True)
    tgz = os.path.join(out, 'bundle.tgz')
    subprocess.check_call(['git', 'archive', '--format=tar.gz', '--prefix=bmcrit/', '-o', tgz, commit], cwd=repo)
    files = git('ls-tree', '-r', '--name-only', commit, cwd=repo).splitlines()
    dirty = bool(git('status', '--porcelain', '--untracked-files=no', cwd=repo)) and git('rev-parse', 'HEAD', cwd=repo) == commit
    man = dict(commit=commit, created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), n_files=len(files),
               bundle_sha256=hashlib.sha256(open(tgz, 'rb').read()).hexdigest(),
               working_tree_had_uncommitted_changes=dirty,
               batch=dict(workdir='bmcrit', reqs='bmcrit/requirements.txt', setup='pip install --no-deps .',
                          cmd='python -m bmcrit.units {arm} {out}', done='{arm_}.json'))
    json.dump(man, open(os.path.join(out, 'manifest.json'), 'w'), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == '__main__':
    main()
