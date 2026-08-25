"""Load raw CSVs, normalise dtypes, cache as parquet."""
import numpy as np
import pandas as pd

from config import DATE, ID, INTERIM, SAMPLE_SUB, TARGET, TEST_CSV, TRAIN_CSV

DTYPES = {ID: "string", "guc": "int32", "lokasyon": "string"}


def _split_lokasyon(df):
    """Parse 'İL>BÖLGE>İLÇE' into columns.

    Depth is ragged: İzmir rows are 3-level ('İZMİR>METROPOL>KONAK'), Manisa
    rows are 2-level ('MANİSA>KULA'). `expand=True` pads the short rows with
    None on the RIGHT, so indexing the last positional column puts NA in `ilce`
    for every Manisa row -- 27% of train -- and the district name lands in
    `bolge` instead. Take the last NON-NULL part for `ilce`, and only treat the
    middle part as a region when it actually exists.
    """
    parts = df["lokasyon"].str.split(">", expand=True)
    depth = df["lokasyon"].str.count(">").astype("int16") + 1
    df["il"] = parts[0].astype("string")
    # ilce = last non-null part, positionally selected per row.
    idx = (depth - 1).to_numpy()
    arr = parts.to_numpy(dtype=object)
    df["ilce"] = pd.Series(arr[np.arange(len(df)), idx], index=df.index).astype("string")
    # bolge exists only at depth 3; NA at depth 2 rather than a duplicated ilce.
    df["bolge"] = (parts[1].astype("string").where(depth >= 3)
                   if parts.shape[1] > 1 else pd.Series(pd.NA, index=df.index, dtype="string"))
    df["lok_depth"] = depth.astype("int8")
    return df


def _id_prefixes(df):
    """tanim encodes a substation/feeder hierarchy -- prefixes are the single
    strongest cold-start signal we found (prefix6+guc: R^2=0.59 on log level)."""
    s = df[ID].astype(str)
    for k in (3, 4, 5, 6):
        df[f"tanim_p{k}"] = s.str[:k].astype("string")
    df["tanim_len"] = s.str.len().astype("int8")
    return df


def load_train(use_cache=True):
    cache = INTERIM / "train.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(TRAIN_CSV, dtype=DTYPES, parse_dates=[DATE])
    df[TARGET] = df[TARGET].astype("float64")
    df = _split_lokasyon(_id_prefixes(df))
    df = df.sort_values([ID, DATE]).reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def load_test(use_cache=True):
    cache = INTERIM / "test.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(TEST_CSV, dtype={**DTYPES, "id": "string"}, parse_dates=[DATE])
    df = _split_lokasyon(_id_prefixes(df))
    df = df.sort_values([ID, DATE]).reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    return df


def load_sample_submission():
    return pd.read_csv(SAMPLE_SUB, dtype={"id": "string"})


def make_id(df):
    """Rebuild the submission id: '<tanim>_<YYYY-MM-DD>'."""
    return df[ID].astype(str) + "_" + df[DATE].dt.strftime("%Y-%m-%d")


if __name__ == "__main__":
    tr, te = load_train(False), load_test(False)
    print("train", tr.shape, "test", te.shape)
    print(tr.dtypes)
    print("cached to", INTERIM)
