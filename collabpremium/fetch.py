"""Download the two analysis tables of the paper.

    from collabpremium import fetch
    fetch.download("data/derived")

The tables are part of the GitHub repository (release DATA_TAG) and of its
Zenodo archive. They are taken from the tagged GitHub release first and from the
Zenodo record if GitHub cannot be reached. Each file is checked against the
SHA-256 checksum recorded when the tables were built, so a reproduction run uses
exactly the data of the paper.
"""
import hashlib, io, os, zipfile
import requests

REPO = "ComplexSystemsIntelligence/who-gains-crossing-borders"
DATA_TAG = "v1.0.0"                  # release whose data/derived/ holds the tables
ZENODO_RECORD = "24715110"           # Zenodo record of release v1.0.0 (concept DOI 10.5281/zenodo.24715109)
FILES = {                            # file name -> SHA-256 of the archived version
    "works.parquet": "8a135b910e8f468af08c60341c132bc207e284ba87b7339d7b650657ffa4af6c",
    "author_works.parquet": "03899c8342de631504e35b1a6f2678b062853fe660c7fdb1550e6642daee1a88",
    "audit.json": "f5d98b8608638e520d6d7bc1739c7147e455455896bb83bd8e3511674645545a",
}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _ok(dest, name, files):
    path = os.path.join(dest, name)
    return os.path.exists(path) and sha256(path) == files[name]


def _get(url, path):
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(path + ".part", "wb") as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
    os.replace(path + ".part", path)


def _from_zenodo(dest, names, record):
    """Extract the tables from the release archive stored in the Zenodo record."""
    meta = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60).json()
    url = [f for f in meta["files"] if f["key"].endswith(".zip")][0]["links"]["self"]
    with zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=1800).content)) as z:
        for member in z.namelist():
            base = os.path.basename(member)
            if base in names and member.rsplit("/", 1)[0].endswith("data/derived"):
                with open(os.path.join(dest, base), "wb") as f:
                    f.write(z.read(member))


def download(dest="data/derived", files=FILES, tag=DATA_TAG, record=ZENODO_RECORD):
    """Fetch the tables into `dest` unless verified copies are already there."""
    os.makedirs(dest, exist_ok=True)
    missing = [n for n in files if not _ok(dest, n, files)]
    for name in missing:
        try:
            _get(f"https://raw.githubusercontent.com/{REPO}/{tag}/data/derived/{name}",
                 os.path.join(dest, name))
        except requests.RequestException as e:
            print(f"GitHub download of {name} failed ({e}); trying Zenodo")
    still = [n for n in missing if not _ok(dest, n, files)]
    if still and record != "PENDING":
        _from_zenodo(dest, still, record)
    for name in missing:
        if not _ok(dest, name, files):
            raise RuntimeError(f"{name}: no copy matching the archived checksum {files[name]} could be obtained")
        print(f"downloaded {name} ({os.path.getsize(os.path.join(dest, name)) / 1e6:.1f} MB), checksum verified")
    return dest
