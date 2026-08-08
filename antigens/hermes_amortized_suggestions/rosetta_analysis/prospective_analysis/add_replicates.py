
import pandas as pd


filenames = [
    '4jhw_raw_data',
    '3rrr_raw_data',
    '1oan_raw_data',
    '1ok8_raw_data',
]

for filename in filenames:
    df1 = pd.read_csv(f"{filename}.csv")

    num_replicates = df1["replicate"].max()

    df2 = pd.read_csv(f"thirty_replicates_prospective/{filename}.csv")
    df2["replicate"] = df2["replicate"] + num_replicates

    df = pd.concat([df1, df2], ignore_index=True)
    df['replicate'] = df['replicate'].astype(int)
    df = df.sort_values('replicate', kind='stable')
    df = df.sort_values('base_name', kind='stable')
    num_replicates_all = df["replicate"].max()

    df.to_csv(f"{filename}_{num_replicates_all}_replicates.csv", index=False)

    
