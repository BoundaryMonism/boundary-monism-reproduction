"""Fetch the public data of Herce Castanon et al. (2019) from OSF (doi 10.17605/OSF.IO/QYNJG).

    python -m bmcrit.herce.fetch [DEST]

Downloads the five files the reanalysis reads into DEST (default: data/herce in the repository; the folder is not
tracked), under the names analysis.FILES uses, and checks each file's SHA-256 against the copy the reported analysis
read. A file already present with the right hash is not downloaded again. The data are the authors'; see their OSF
project for terms of use. Nothing here redistributes them."""
import os, sys, time, hashlib, urllib.request, urllib.error

# local name -> (OSF download id, OSF file name, SHA-256 of the file the reported analysis read)
SOURCES = {
    'data_Exp_1236.mat': ('syj76', 'Data/data_human_noise_blindness_Exp_1236.mat',
                          'bb21f0252fb9e09dfee772a746327606638a5a328c282546b29c970eb46dce18'),
    'data_models.mat': ('s52yu', 'Data/data_human_noise_blindness_models.mat',
                        '57ccb68a06e7038937c1ad62953a62f84bcaa507016f37de1b56579fcce582df'),
    'model_noise_fits.mat': ('en4dk', 'Data/model_noise_fits.mat',
                             'fb7fdc247c6e9136c3c5e4c0755632da0c3eb8286ad95c45a113a775874031a5'),
    'SummaryBestNoiseFits.mat': ('5c6bff738d5d98001c2eb991', 'Stats/SummaryBestNoiseFits.mat',
                                 'bbd49331b635860d20e5d8e703a2c89ec38816444dd4538dfa9e063c74c51e34'),
    'table_avg_bic_diffs.mat': ('fd25w', 'Stats/table_avg_bic_diffs.mat',
                                '73c9d623cb21215007afd4218e12ebeaccec380138465cfb746568e79d77a89c'),
}
URL = 'https://osf.io/download/%s/'


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def verified(dest):
    """True when every file is present in dest with the expected hash."""
    return all(os.path.exists(os.path.join(dest, n)) and sha256(os.path.join(dest, n)) == h for n, (_, _, h) in SOURCES.items())


def _get(url, timeout, tries, log):
    """GET with retries on network errors and server errors (5xx, 429), waiting 5, 10, 20 ... seconds between tries"""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'bmcrit-repro'})
            with urllib.request.urlopen(req, timeout=timeout) as r: return r.read()
        except urllib.error.HTTPError as ex:
            if ex.code < 500 and ex.code != 429 or k == tries - 1: raise
            err = ex
        except (urllib.error.URLError, OSError) as ex:
            if k == tries - 1: raise
            err = ex
        log('retrying after', err); time.sleep(5 * 2 ** k)


def fetch(dest, timeout=120, log=print, tries=5):
    """Download what is missing, retrying transient network errors; returns True when every file is present and
    verified."""
    os.makedirs(dest, exist_ok=True)
    for name, (oid, osf_name, h) in SOURCES.items():
        p = os.path.join(dest, name)
        if os.path.exists(p) and sha256(p) == h: continue
        b = _get(URL % oid, timeout, tries, log)
        if hashlib.sha256(b).hexdigest() != h:
            raise ValueError('hash mismatch for %s (OSF %s)' % (name, osf_name))
        with open(p + '.tmp', 'wb') as f: f.write(b)
        os.replace(p + '.tmp', p); log('fetched', osf_name, len(b), 'bytes')
    return verified(dest)


def default_dest():
    from ..paths import root
    return os.path.join(root(), 'data', 'herce')


if __name__ == '__main__':
    d = sys.argv[1] if len(sys.argv) > 1 else default_dest()
    print('ok' if fetch(d) else 'incomplete', d)
