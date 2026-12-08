import os
import pandas as pd

expected_files = [
    "results/step5_summary.csv",
    "results/step6_distance.csv",
    "results/step8_magnitude.csv",
    "results/step9_summary.txt",
    "figures/step7_spectrogram.png",
]

print("=== File check ===")
for path in expected_files:
    status = "OK" if os.path.exists(path) else "MISSING"
    print(f"{path}: {status}")

if os.path.exists("results/step8_magnitude.csv"):
    mag_df = pd.read_csv("results/step8_magnitude.csv")
    print("\n=== Magnitude & PGV summary ===")
    print(mag_df.to_string(index=False))

    if mag_df["magnitude_M"].notna().any():
        valid = mag_df.dropna(subset=["magnitude_M"])
        mean_m = valid["magnitude_M"].mean()
        diff_m = valid["magnitude_M"].max() - valid["magnitude_M"].min()
        print(f"\nMean M: {mean_m:.3f} | Spread (max - min): {diff_m:.3f}")
    else:
        print("\nNote: magnitude_M is NaN because distances R are not set yet.")