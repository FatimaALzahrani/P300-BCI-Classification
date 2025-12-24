import os
import numpy as np
import matplotlib.pyplot as plt
import mne
import warnings

warnings.filterwarnings("ignore")

# -----------------------------
# 0) Directories
# -----------------------------
WORK_DIR = os.path.join(os.path.expanduser("~"), "p300_bci_results")
FIGURES_DIR = os.path.join(WORK_DIR, "figures")
RESULTS_DIR = os.path.join(WORK_DIR, "results")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("\n[1] Loading REAL EEG data (MNE sample)...")
data_path = mne.datasets.sample.data_path()
raw_fname = os.path.join(data_path, "MEG", "sample", "sample_audvis_raw.fif")

raw0 = mne.io.read_raw_fif(raw_fname, preload=True, verbose=False)
print(f"✓ Raw loaded: {len(raw0.ch_names)} channels (all types), sfreq={raw0.info['sfreq']} Hz")

# -----------------------------
# 2) Find stim channel + events (BEFORE picking EEG)
# -----------------------------
print("\n[2] Finding stim channel and extracting events...")
stim_candidates = [ch for ch in raw0.ch_names if ch.upper().startswith("STI") or "STIM" in ch.upper()]
if len(stim_candidates) == 0:
    stim_picks = mne.pick_types(raw0.info, stim=True)
    stim_candidates = [raw0.ch_names[p] for p in stim_picks] if len(stim_picks) else []

if len(stim_candidates) == 0:
    raise RuntimeError("No stim channel found in raw. Cannot extract events.")

stim_channel = stim_candidates[0]
print(f"✓ Using stim channel: {stim_channel}")

events = mne.find_events(raw0, stim_channel=stim_channel, verbose=False)
print(f"✓ Found {len(events)} events")

unique_codes = np.unique(events[:, 2])
print(f"✓ Available event codes in this file: {unique_codes}")

# In your case it's only [5]. We'll ERP-lock to that event.
event_code = int(unique_codes[0])
event_id = {f"Event_{event_code}": event_code}

events_use = events[events[:, 2] == event_code]
if len(events_use) == 0:
    raise RuntimeError(f"No events found for code {event_code} (unexpected).")

# -----------------------------
# 3) Keep EEG only + resample
# -----------------------------
print("\n[3] Picking EEG channels + resampling...")
raw = raw0.copy()
raw.pick("eeg", exclude="bads")

# Resample to 256 for speed + consistency
raw.resample(256, verbose=False)
sfreq = raw.info["sfreq"]
print(f"✓ EEG ready: {len(raw.ch_names)} channels, sfreq={sfreq} Hz")

# -----------------------------
# 4) Filter + Epoching
# -----------------------------
print("\n[4] Filtering + Epoching (-200ms to 800ms) ...")
raw_filt = raw.copy().filter(l_freq=0.5, h_freq=30.0, fir_design="firwin", verbose=False)

tmin, tmax = -0.2, 0.8
baseline = (tmin, 0.0)

epochs = mne.Epochs(
    raw_filt,
    events_use,
    event_id=event_id,
    tmin=tmin,
    tmax=tmax,
    baseline=baseline,
    preload=True,
    detrend=None,
    verbose=False,
)

print(f"✓ Epochs created: {len(epochs)} epochs, {len(epochs.ch_names)} EEG channels")

# Save epochs arrays
np.save(os.path.join(RESULTS_DIR, "epochs_data.npy"), epochs.get_data())
np.save(os.path.join(RESULTS_DIR, "epochs_times.npy"), epochs.times)
np.save(os.path.join(RESULTS_DIR, "channel_names.npy"), np.array(epochs.ch_names, dtype=object))

# -----------------------------
# 5) Compute ERP (Evoked average)
# -----------------------------
print("\n[5] Computing ERP (evoked average)...")
evoked = epochs.average()
mne.write_evokeds(os.path.join(RESULTS_DIR, f"evoked_event_{event_code}-ave.fif"), evoked, overwrite=True)
print("✓ ERP computed and saved as .fif")

# -----------------------------
# 6) Plot & Save: 2x2 channels (first 4 EEG)
# -----------------------------
print("\n[6] Plotting ERP waveform figure and saving...")

# pick first 8 channels for storage/plots, but show first 4 in 2x2
plot_chs = evoked.ch_names[:min(8, len(evoked.ch_names))]
evoked_plot = evoked.copy().pick(plot_chs)

times_ms = evoked_plot.times * 1000.0
data = evoked_plot.data

# SEM shading
ep_data = epochs.copy().pick(plot_chs).get_data()  # (n_ep, ch, t)
sem = ep_data.std(axis=0) / np.sqrt(ep_data.shape[0]) if ep_data.shape[0] >= 2 else None

n_plot = min(4, len(plot_chs))
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f"ERP from REAL EEG — Event code {event_code}\n"
    "Epochs: -200..800ms | Baseline: -200..0ms | Filter: 0.5–30 Hz",
    fontsize=14, fontweight="bold", y=0.98
)

axes = axes.flat
for i in range(4):
    ax = axes[i]
    if i >= n_plot:
        ax.axis("off")
        continue

    ch = plot_chs[i]
    ax.plot(times_ms, data[i, :], linewidth=2.2, label="ERP (mean)")

    if sem is not None:
        ax.fill_between(times_ms, data[i, :] - sem[i, :], data[i, :] + sem[i, :], alpha=0.2, label="SEM")

    ax.axvspan(300, 600, alpha=0.12, label="300–600 ms window")
    ax.axhline(0, linestyle="--", linewidth=0.9, alpha=0.4)
    ax.axvline(0, linestyle="--", linewidth=0.9, alpha=0.4)

    ax.set_title(ch, fontweight="bold")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Amplitude (V)")
    ax.grid(True, alpha=0.25, linestyle=":")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_xlim(-200, 800)

plt.tight_layout()
fig_path = os.path.join(FIGURES_DIR, f"erp_event_{event_code}_waveforms.png")
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✓ Saved: {fig_path}")

# -----------------------------
# 7) Optional: Topomaps at key latencies (very useful for P300-style reports)
# -----------------------------
print("\n[7] Plotting topomaps (optional) and saving...")

# Need montage for topomap; sample often has it, but to be safe:
try:
    # If there is no montage, set a standard montage
    if raw.get_montage() is None:
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
        evoked.set_montage("standard_1020")
except Exception:
    pass

# Choose times in seconds
topo_times = [0.300, 0.450, 0.600]
try:
    fig_topo = evoked.plot_topomap(times=topo_times, ch_type="eeg", show=False)
    topo_path = os.path.join(FIGURES_DIR, f"erp_event_{event_code}_topomaps.png")
    fig_topo.savefig(topo_path, dpi=300, bbox_inches="tight")
    plt.close(fig_topo)
    print(f"✓ Saved: {topo_path}")
except Exception as e:
    print("! Topomap plot skipped (not critical). Reason:", str(e))

print("\n" + "=" * 80)
print("ERP COMPLETE (STIM EVENTS → EPOCHS → ERP → SAVE FIGURES)")
print("=" * 80)
print(f"\nFigures folder:\n  {FIGURES_DIR}")
print(f"Results folder:\n  {RESULTS_DIR}")
