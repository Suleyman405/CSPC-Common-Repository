import os
import numpy as np
import pandas as pd

os.makedirs("results", exist_ok=True)

# При необходимости подставь найденные расстояния R (в км) для A и B, например: {"A": 45.2, "B": 120.0}
DISTANCES_KM = {
    "A": None,
    "B": None,
}

records = []

for name in ["A", "B"]:
    df = pd.read_csv(f"data/seismogram_{name}.csv")
    horiz = np.hypot(df["N"].to_numpy(), df["E"].to_numpy())

    # Скорость грунта в таблице в mm/s -> переводим в cm/s (1 cm/s = 10 mm/s)
    pgv_mm_s = float(np.max(horiz))
    pgv_cm_s = pgv_mm_s / 10.0

    r_km = DISTANCES_KM.get(name)
    if r_km is not None and r_km > 0 and pgv_cm_s > 0:
        # Типовая эмпирическая оценка локальной/поверхностной магнитуды через log10(PGV) и log10(R)
        mag = np.log10(pgv_cm_s) + 2.3 * np.log10(r_km) + 1.4
    else:
        mag = np.nan

    records.append({
        "seismogram": name,
        "pgv_mm_s": pgv_mm_s,
        "pgv_cm_s": pgv_cm_s,
        "distance_km": r_km if r_km is not None else np.nan,
        "magnitude_M": mag,
    })

out_df = pd.DataFrame(records)
out_df.to_csv("results/step8_magnitude.csv", index=False)

print(out_df.to_string(index=False))
print("Saved results/step8_magnitude.csv")