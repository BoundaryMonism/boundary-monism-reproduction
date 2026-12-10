# Batch bundles

`make_bundle.py` builds an AWS Batch bundle from one commit of this repository: `git archive` of that commit under
`bmcrit/`, plus a `manifest.json` with the full commit hash and the bundle's SHA-256. Runs on Batch, and experiments
anywhere else, use a bundle built from a commit of this repository, so every stored output can be traced to the exact
code that produced it.

```
python batch/make_bundle.py HEAD            # writes runs/bundle-<hash>/bundle.tgz and manifest.json
```

The manifest's `batch` block gives the runner settings for criterion units (one `FAMILY:ARM:REGION` per arm line).
Store the manifest with the outputs it produced.
