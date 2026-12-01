"""Download the two analysis tables from the Zenodo record of the paper.

    from collabpremium import fetch
    fetch.download("data/derived")

Each file is checked against the SHA-256 checksum recorded when the tables were
built, so a reproduction run uses exactly the data of the paper.
"""
import hashlib, os
import requests

ZENODO_RECORD = "PENDING"            # Zenodo record id of the deposit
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


def download(dest="data/derived", record=ZENODO_RECORD, files=FILES):
    """Fetch the tables into `dest` unless verified copies are already there."""
    os.makedirs(dest, exist_ok=True)
    for name, digest in files.items():
        path = os.path.join(dest, name)
        if os.path.exists(path) and sha256(path) == digest:
            continue
        url = f"https://zenodo.org/records/{record}/files/{name}?download=1"
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                for b in r.iter_content(1 << 20):
                    f.write(b)
        os.replace(path + ".part", path)
        got = sha256(path)
        if got != digest:
            raise RuntimeError(f"{name}: checksum {got} does not match the archived version {digest}")
        print(f"downloaded {name} ({os.path.getsize(path) / 1e6:.1f} MB), checksum verified")
    return dest
