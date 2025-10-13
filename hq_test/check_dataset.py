import pandas as pd

# Requires either: pip install pyarrow  (or fastparquet)
# df = pd.read_parquet("/fsx/hanqing/lucky_rl_v2/verl/data/deepmath/train.parquet")   # adjust path if needed
# df = pd.read_parquet("/fsx/hanqing/lucky_rl/data/benchmarks/aime24.parquet")   # adjust path if needed
# df=pd.read_parquet("/fsx/hanqing/lucky_rl_v2/verl/data/benchmarks/processed/aime24_processed.parquet")
df=pd.read_parquet("/fsx/hanqing/lucky_rl_v2/verl/data/benchmarks/processed/amc23_processed.parquet")
# print(df.iloc[0])                        # first row as a Series

print(df.columns)
print(f"Total rows: {len(df)}")

# If you prefer a 1-row DataFrame:
# print(df.head(1))
print(df.info())
print(df.sample(10, random_state=0))  # quick peek without flooding your terminal

# print one row with full content
pd.set_option('display.max_colwidth', None)
print(df.iloc[0])

