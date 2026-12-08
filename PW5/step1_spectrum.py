import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/seismogram_A.csv")
t = df["time_s"].to_numpy()
z_mm = df["Z"].to_numpy() * 1000.0
n_mm = df["N"].to_numpy() * 1000.0
e_mm = df["E"].to_numpy() * 1000.0

fs = 1.0 / (t[1] - t[0])
print(f"Sampling rate fs: {fs:.2f} Hz")
print(f"Duration: {t[-1] - t[0]:.2f} s, samples: {len(t)}")

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
channels = [("Z (vertical)", z_mm), ("N (north-south)", n_mm), ("E (east-west)", e_mm)]

for ax, (label, sig) in zip(axes, channels):
    ax.plot(t, sig, linewidth=0.7)
    ax.set_ylabel(f"{label}\n[mm/s]")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time [s]")
fig.suptitle("Seismogram A — All Channels")
plt.tight_layout()
plt.savefig("figures/step1_all_channels.png", dpi=150)
plt.show()

mask_60 = t <= 60.0
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))

for ax, (label, sig) in zip(axes, channels):
    ax.plot(t[mask_60], sig[mask_60], linewidth=0.8)
    ax.set_ylabel(f"{label}\n[mm/s]")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time [s]")
fig.suptitle("Seismogram A — First 60 Seconds")
plt.tight_layout()
plt.savefig("figures/step1_first_60s.png", dpi=150)
plt.show()