import argparse
import os
import tarfile

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-dir", default="splits")
    ap.add_argument("--tar", default="public_images.tar.bz2")
    ap.add_argument("--out", default="images_subset")
    a = ap.parse_args()

    names = ["val", "test", "train"]
    ids = pd.concat([pd.read_csv(f"{a.splits_dir}/{n}.csv", usecols=["id"]) for n in names])["id"]
    wanted = set(ids.astype(str) + ".jpg")

    os.makedirs(a.out, exist_ok=True)
    wanted -= set(os.listdir(a.out))          # skip anything already extracted
    total, found = len(wanted), set()
    print(f"looking for {total} images")

    if total:
        with tarfile.open(a.tar, mode="r|bz2") as tar:   # one pass, front to back
            for m in tar:
                if not m.isfile():
                    continue
                base = os.path.basename(m.name)
                if base in wanted:
                    with open(os.path.join(a.out, base), "wb") as f:
                        f.write(tar.extractfile(m).read())
                    found.add(base)
                    if len(found) % 200 == 0:
                        print(f"{len(found)}/{total} found", flush=True)
                    if found == wanted:
                        break

    missing = sorted(wanted - found)
    print(f"found {len(found)} of {total}; missing {len(missing)}")
    pd.Series(missing, name="file").to_csv(f"{a.splits_dir}/missing_val_test.csv", index=False)


if __name__ == "__main__":
    main()