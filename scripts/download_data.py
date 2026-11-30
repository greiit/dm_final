import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "data" / "raw"
TARGET = OUT / "diabetic_data.csv"
ZIP_URL = ("https://archive.ics.uci.edu/static/public/296/"
           "diabetes+130-us+hospitals+for+years+1999-2008.zip")
# SHA-1 of the original UCI diabetic_data.csv (19,159,383 bytes)
SHA1 = "149dad394c0950f87a04a50a0875084681f2a311"
MIRRORS = [
    "https://raw.githubusercontent.com/angelmanzur/Diabetes_130Hospitals/master/dataset_diabetes/diabetic_data.csv",
    "https://raw.githubusercontent.com/swengzju/Predicting-Diabetes-Patient-Readmission/master/diabetic_data.csv",
    "https://raw.githubusercontent.com/moggirain/Hospital_readmission_prediction/master/diabetic_data.csv",
]


def extract_csvs(zip_bytes: bytes) -> bool:
    """Find diabetic_data.csv (and IDs_mapping.csv) in a zip, also inside nested zips."""
    found = False
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            base = name.rsplit("/", 1)[-1]
            if base in ("diabetic_data.csv", "IDs_mapping.csv"):
                (OUT / base).write_bytes(zf.read(name))
                found = found or base == "diabetic_data.csv"
            elif base.endswith(".zip"):
                found = extract_csvs(zf.read(name)) or found
    return found


def from_uci_zip() -> bool:
    print(f"Downloading {ZIP_URL} ...")
    with urllib.request.urlopen(ZIP_URL, timeout=120) as r:
        return extract_csvs(r.read())


def from_ucimlrepo() -> bool:
    from ucimlrepo import fetch_ucirepo
    print("Falling back to ucimlrepo.fetch_ucirepo(id=296) ...")
    df = fetch_ucirepo(id=296).data.original  
    df.to_csv(TARGET, index=False)
    return True


def from_github_mirror() -> bool:
    """Copies of the original UCI CSV kept in public GitHub repos.

    Used when UCI is unreachable (e.g. its SSL certificate expired). The SHA-1 checksum
    guarantees the file is byte-identical to the original UCI diabetic_data.csv.
    """
    for url in MIRRORS:
        print(f"Trying mirror {url} ...")
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
        except Exception as e:
            print(f"  failed: {e}")
            continue
        if hashlib.sha1(data).hexdigest() != SHA1:
            print("  checksum mismatch, skipping")
            continue
        TARGET.write_bytes(data)
        print("  checksum OK (identical to the UCI file)")
        return True
    return False


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        print(f"{TARGET} already exists, nothing to do.")
        return
    for method in (from_uci_zip, from_ucimlrepo, from_github_mirror):
        try:
            if method():
                break
        except Exception as e:  
            print(f"  failed: {e}")
    else:
        raise SystemExit("Could not download the data. See the docstring for the manual download.")
    n = sum(1 for _ in TARGET.open()) - 1
    print(f"Saved {n:,} rows to {TARGET}")


if __name__ == "__main__":
    main()