import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("figures", exist_ok=True)

df = pd.read_csv("data/seismogram_A.csv")
t = df["time_s"].to_numpy()
z = df["Z"].to_numpy()
fs = 1.0 / (t[1] - t[0])
n = len(z)

x_fft = np.fft.fft(z)
freqs = np.fft.fftfreq(n, d=1.0 / fs)
amp = np.abs(x_fft) / n * 2.0

fig, axes = plt.subplots(2, 1, figsize=(10, 6))

axes[0].plot(np.arange(n), amp, linewidth=0.7)
axes[0].set_title("Amplitude vs Array Index (Channel Z)")
axes[0].set_xlabel("Index")
axes[0].set_ylabel("Amplitude")
axes[0].grid(True, alpha=0.3)

axes[1].plot(freqs, amp, linewidth=0.7)
axes[1].set_title("Amplitude vs Frequency (Channel Z)")
axes[1].set_xlabel("Frequency [Hz]")
axes[1].set_ylabel("Amplitude")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figures/step2_fft_index_and_freq.png", dpi=150)
plt.show()

mask_60 = t <= 60.0
z_60 = z[mask_60]
n_60 = len(z_60)

x_60 = np.fft.fft(z_60)
freqs_60 = np.fft.fftfreq(n_60, d=1.0 / fs)
amp_60 = np.abs(x_60) / n_60 * 2.0

pos_all = freqs > 0
pos_60 = freqs_60 > 0

plt.figure(figsize=(9, 5))
plt.loglog(freqs[pos_all], amp[pos_all], label="Whole record", linewidth=0.8)
plt.loglog(freqs_60[pos_60], amp_60[pos_60], label="First 60 s", linewidth=0.8, alpha=0.85)
plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude")
plt.title("Log-Log Spectrum: First 60 s vs Whole Record")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("figures/step2_loglog_spectra.png", dpi=150)
plt.show()