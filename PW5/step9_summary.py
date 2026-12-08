import os
import pandas as pd

os.makedirs("results", exist_ok=True)

mag_path = "results/step8_magnitude.csv"
if not os.path.exists(mag_path):
    raise FileNotFoundError("Сначала запусти step8_magnitude.py, чтобы появился results/step8_magnitude.csv")

mag_df = pd.read_csv(mag_path)

summary_lines = []
for _, row in mag_df.iterrows():
    name = row["seismogram"]
    pgv_cm = row["pgv_cm_s"]
    r_km = row["distance_km"]
    m_val = row["magnitude_M"]
    summary_lines.append(
        f"Seismogram {name}: PGV = {pgv_cm:.6f} cm/s | R = {r_km} km | M = {m_val}"
    )

report_text = "\n".join(summary_lines) + "\n"
with open("results/step9_summary.txt", "w", encoding="utf-8") as f:
    f.write(report_text)

print(report_text.strip())
print("Saved results/step9_summary.txt")