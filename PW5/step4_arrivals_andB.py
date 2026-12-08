import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

VP = 6.2
VS = 3.6


def bandpass(sig, fs, lowcut=1.0, highcut=10.0, order=4):
    nyq = 0.5 * fs
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, sig)


for name, filename in [("A", "data/seismogram_A.csv"), ("B", "data/seismogram_B.csv")]:
    df = pd.read_csv(filename)
    t = df["time_s"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    ch_mm = {
        "Z": df["Z"].to_numpy() * 1000.0,
        "N": df["N"].to_numpy() * 1000.0,
        "E": df["E"].to_numpy() * 1000.0,
    }
    ch_filt = {k: bandpass(v, fs, lowcut=1.0, highcut=10.0) for k, v in ch_mm.items()}

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    for ax, k in zip(axes, ["Z", "N", "E"]):
        ax.plot(t, ch_filt[k], linewidth=0.7)
        ax.set_ylabel(f"{k} [mm/s]")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle(f"Seismogram {name} - Filtered Channels (1-10 Hz)")
    plt.tight_layout()
    out_img = f"figures/step4_filtered_{name}.png"
    plt.savefig(out_img, dpi=150)
    print(f"Saved {out_img}")

if "agg" not in matplotlib.get_backend().lower():
    plt.show()