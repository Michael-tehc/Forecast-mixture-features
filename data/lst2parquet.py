"""Reads `.lst` files from NASA.

1. Converts [year, ordinal_day, hour, minute] to datetime.
2. Treats 99999.9 as missing value
"""
from io import StringIO
import polars as pl

def load_lst(fpath):
    print('Load', fpath)
    with open(fpath) as f:
        comma_separated_data = "\n".join(
            ','.join(line.split())
            for line in f
        )
    return pl.read_csv(
        StringIO(comma_separated_data), has_header=False,
        schema_overrides=[pl.Int16, pl.Int16, pl.Int8, pl.Int8] + [pl.Float64]*8,
        new_columns='year day hour minute BX BY_GSE BZ_GSE BY_GSM BZ_GSM Vx Vy Vz'.split(),
        null_values='99999.9'
    ).select(
        # Convert ordinal days (1 - 365) to proper dates
        pl.date(pl.col("year"), 1, 1)
        .dt.offset_by(pl.format("{}d", pl.col("day") - 1)) # Add (ordinal_day - 1) days
        .alias("date"),
        pl.exclude('year', 'day')
    ).select(
        pl.datetime(
            pl.col('date').dt.year(),
            pl.col('date').dt.month(),
            pl.col('date').dt.day(),
            pl.col('hour'),
            pl.col('minute')
        ).alias('datetime'),
        pl.exclude('date', 'hour', 'minute')
    )

def load_lst_all(fpaths: list[str]):
    return pl.concat(
        load_lst(fpath) for fpath in fpaths
    ).sort('datetime')

if __name__ == '__main__':
    fnames = '''
    omni_min_20200101-20250101/omni_min_20200101-20210101.lst
    omni_min_20200101-20250101/omni_min_20210101-20220101.lst
    omni_min_20200101-20250101/omni_min_20220101-20230101.lst
    omni_min_20200101-20250101/omni_min_20230101-20240101.lst
    omni_min_20200101-20250101/omni_min_20240101-20250101.lst
    '''
    # 1. Read original minute data
    df = load_lst_all(fname for f in fnames.splitlines() if (fname := f.strip()))
    print('shape:', df.shape)
    df.write_parquet("omni_min_20200101-20250101.parquet")

    # 2. Convert to hourly data
    df.group_by_dynamic(
        'datetime', every="1h"
    ).agg(
        pl.col('BX BY_GSE BZ_GSE BY_GSM BZ_GSM Vx Vy Vz'.split()).last()
    ).write_parquet("omni_min_20200101-20250101_1h.parquet")
    print('DONE')
