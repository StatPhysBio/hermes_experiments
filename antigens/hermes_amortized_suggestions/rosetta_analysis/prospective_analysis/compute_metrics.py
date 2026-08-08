
import pandas as pd

def compute_rosetta_stats(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    
    def stats(group):
        values = group["Rosetta_REU"]
        top5 = values.nsmallest(5).mean()
        return pd.Series({
            "overall_mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "top5_avg": top5,
        })
    
    return df.groupby("base_name").apply(stats).reset_index()

pdbids = [
    '4jhw',
    '3rrr',
    '1oan',
    '1ok8',
]

for pdbid in pdbids:
    result = compute_rosetta_stats(f"{pdbid}_raw_data_50_replicates.csv")
    result.to_csv(f"{pdbid}_total_metrics_50_replicates.csv", index=False)

