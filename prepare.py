"""Download NIH files, audit decoded pixels and split whole patients."""
import ast
import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results"
CLASSES = ["Uninfected", "Parasitized"]
BASE = "https://data.lhncbc.nlm.nih.gov/public/Malaria/"


def fetch(name):
    path = ROOT / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE + name, tmp)
        tmp.replace(path)
    return path


def split_patients(df):
    counts = pd.crosstab(df.patient, df.label)
    cell_counts = counts.to_numpy()
    totals = cell_counts.sum(axis=0)
    target = np.array([.70, .15, .15])[:, None]
    rng = np.random.default_rng(42)
    best = float("inf")
    for _ in range(2000):
        groups = np.split(rng.permutation(len(counts)), [round(.7*len(counts)), round(.85*len(counts))])
        fractions = np.array([cell_counts[g].sum(axis=0) / totals for g in groups])
        error = np.max(np.abs(fractions - target))
        if error < best:
            best = error
            assignment = {p: s for g, s in zip(groups, ["train", "validation", "test"])
                          for p in counts.index[g]}
    return df.patient.map(assignment)


def prepare():
    OUT.mkdir(exist_ok=True)
    rows, issues, seen, conflicting = [], [], {}, set()
    with zipfile.ZipFile(fetch("cell_images.zip")) as archive:
        for label, cls in enumerate(CLASSES):
            mapping = {}
            for line in fetch(f"patientid_cellmapping_{cls.lower()}.csv").read_text().splitlines():
                key, names = line.split(",", 1)
                patient = re.search(r"P\d+", key)
                for name in ast.literal_eval(names.rstrip(',')):
                    mapping[name] = patient.group() if patient else key.strip()
            folder = DATA / cls
            folder.mkdir(parents=True, exist_ok=True)
            for item in sorted(archive.namelist()):
                path = Path(item)
                if path.parent.name != cls or path.suffix.lower() != ".png":
                    continue
                raw = archive.read(item)
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    issues.append((item, "corrupt"))
                    continue
                digest = hashlib.sha256(str(img.shape).encode() + img.tobytes()).hexdigest()
                if digest in seen:
                    issues.append((item, "duplicate"))
                    if seen[digest] != label:
                        conflicting.add(digest)
                    continue
                seen[digest] = label
                dest = folder / path.name
                dest.write_bytes(raw)
                rows.append((dest.relative_to(ROOT).as_posix(), label, mapping[path.name],
                             img.shape[1], img.shape[0], digest))
    df = pd.DataFrame(rows, columns=["path","label","patient","width","height","digest"])
    df = df[~df.digest.isin(conflicting)].copy()
    df["split"] = split_patients(df)
    assert df.groupby("patient").split.nunique().max() == 1
    assert (pd.crosstab(df.split, df.label) > 0).all().all()
    df.to_csv(OUT / "manifest.csv", index=False)
    pd.DataFrame(issues, columns=["path","reason"]).to_csv(OUT / "audit.csv", index=False)
    print(pd.crosstab(df.split, df.label))
    return df


if __name__ == "__main__":
    prepare()

