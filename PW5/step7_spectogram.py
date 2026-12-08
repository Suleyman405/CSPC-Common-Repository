import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import spectrogram

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/seismogram_A.csv")
t = df["time_s"].to_numpy()
z = df["Z"].to_numpy()
fs = 1.0 / (t[1] - t[0])

f, ts, Sxx = spectrogram(z, fs=fs, nperseg=256)
mask = f <= 10.0

fig, ax = plt.subplots(figsize=(10, 5))
pcm = ax.pcolormesh(ts, f[mask], 10.0 * np.log10(Sxx[mask, :]), shading="auto")
ax.set_ylim(0, 10)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Frequency (Hz)")
ax.set_title("Spectrogram of Raw Z Channel (up to 10 Hz)")
fig.colorbar(pcm, ax=ax, label="Power (dB)")
plt.tight_layout()
plt.savefig("figures/step7_spectrogram.png", dpi=150)

if "agg" not in matplotlib.get_backend().lower():
    plt.show()