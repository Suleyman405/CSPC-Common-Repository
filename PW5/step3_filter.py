import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/seismogram_A.csv")
t = df["time_s"].to_numpy()
z = df["Z"].to_numpy() * 1000.0  # mm/s
fs = 1.0 / (t[1] - t[0])

# Полосовой фильтр (например, 1–10 Hz — подстрой под свой спектр со Шага 2)
lowcut = 1.0
highcut = 10.0
nyq = 0.5 * fs
sos = butter(4, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
z_filt = sosfiltfilt(sos, z)

print(f"Filtered Z channel ({lowcut}-{highcut} Hz), fs={fs:.2f} Hz")

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

axes[0].plot(t, z, linewidth=0.7)
axes[0].set_title("Raw Channel Z")
axes[0].set_ylabel("Amplitude [mm/s]")
axes[0].grid(True, alpha=0.3)

axes[1].plot(t, z_filt, linewidth=0.7)
axes[1].set_title(f"Bandpass Filtered Channel Z ({lowcut}-{highcut} Hz)")
axes[1].set_xlabel("Time [s]")
axes[1].set_ylabel("Amplitude [mm/s]")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
out_path = "figures/step3_filtered_Z.png"
plt.savefig(out_path, dpi=150)
print(f"Saved {out_path}")

if "agg" not in matplotlib.get_backend().lower():
    plt.show()