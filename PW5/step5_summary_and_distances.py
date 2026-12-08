import os
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

VP = 6.2  # km/s
VS = 3.6  # km/s
V_FACTOR = (VP * VS) / (VP - VS)  # km/s

# Подставь времена прихода P- и S-волн в секундах (или оставь None)
PICKS = {
    "A": {"t_p": None, "t_s": None},
    "B": {"t_p": None, "t_s": None},
}


def bandpass(sig, fs, lowcut=1.0, highcut=10.0, order=4):
    nyq = 0.5 * fs
    sos = butter(order, [lowcut / nyq, highcut / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, sig)


summary_rows = []

for name, filename in [("A", "data/seismogram_A.csv"), ("B", "data/seismogram_B.csv")]:
    df = pd.read_csv(filename)
    t = df["time_s"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    ch_filt = {
        ch: bandpass(df[ch].to_numpy() * 1000.0, fs, lowcut=1.0, highcut=10.0)
        for ch in ["Z", "N", "E"]
    }
    horiz_amp = np.hypot(ch_filt["N"], ch_filt["E"])

    t_p = PICKS[name]["t_p"]
    t_s = PICKS[name]["t_s"]

    if t_p is not None and t_s is not None and t_s > t_p:
        dt = t_s - t_p
        dist_km = dt * V_FACTOR
        t_origin = t_p - dist_km / VP
    else:
        dt = np.nan
        dist_km = np.nan
        t_origin = np.nan

    summary_rows.append({
        "seismogram": name,
        "t_p_s": t_p,
        "t_s_s": t_s,
        "dt_s_minus_p_s": dt,
        "distance_km": dist_km,
        "t_origin_s": t_origin,
        "max_Z_mm_s": float(np.max(np.abs(ch_filt["Z"]))),
        "max_horiz_mm_s": float(np.max(horiz_amp)),
    })

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 6))

    axes[0].plot(t, ch_filt["Z"], linewidth=0.75, label="Z (filtered)")
    if t_p is not None:
        axes[0].axvline(t_p, color="tab:green", linestyle="--", linewidth=1.2, label=f"t_P = {t_p:.2f} s")
    if t_s is not None:
        axes[0].axvline(t_s, color="tab:red", linestyle="--", linewidth=1.2, label=f"t_S = {t_s:.2f} s")
    axes[0].set_ylabel("Z [mm/s]")
    axes[0].set_title(f"Seismogram {name} — P/S Arrivals & Horizontal Envelope")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, horiz_amp, color="tab:orange", linewidth=0.75, label="sqrt(N^2 + E^2)")
    if t_p is not None:
        axes[1].axvline(t_p, color="tab:green", linestyle="--", linewidth=1.2)
    if t_s is not None:
        axes[1].axvline(t_s, color="tab:red", linestyle="--", linewidth=1.2)
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Horiz [mm/s]")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_img = f"figures/step5_arrivals_{name}.png"
    plt.savefig(out_img, dpi=150)
    print(f"Saved {out_img}")

summary_df = pd.DataFrame(summary_rows)
out_csv = "results/step5_summary.csv"
summary_df.to_csv(out_csv, index=False)
print(f"Saved {out_csv}")
print(summary_df.to_string(index=False))

if "agg" not in matplotlib.get_backend().lower():
    plt.show()