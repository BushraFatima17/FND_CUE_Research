import os, pandas as pd

ids = set(pd.read_csv("splits/train.csv")["id"].astype(str) + ".jpg")
have = set(os.listdir("images_subset"))
print("train images found:", len(ids & have), "of", len(ids))