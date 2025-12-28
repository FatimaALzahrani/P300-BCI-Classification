import os
import numpy as np
import matplotlib.pyplot as plt
import mne
import warnings

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("Loading EEG data...")
data_path = mne.datasets.sample.data_path()
raw_fname = os.path.join(data_path, "MEG", "sample", "sample_audvis_raw.fif")

raw0 = mne.io.read_raw_fif(raw_fname, preload=True, verbose=False)

stim_candidates = [ch for ch in raw0.ch_names if ch.upper().startswith("STI") or "STIM" in ch.upper()]
if len(stim_candidates) == 0:
    stim_picks = mne.pick_types(raw0.info, stim=True)
    stim_candidates = [raw0.ch_names[p] for p in stim_picks] if len(stim_picks) else []

if len(stim_candidates) == 0:
    raise RuntimeError("No stim channel found in raw. Cannot extract events.")

stim_channel = stim_candidates[0]

events = mne.find_events(raw0, stim_channel=stim_channel, verbose=False)

unique_codes = np.unique(events[:, 2])

event_code = int(unique_codes[0])
event_id = {f"Event_{event_code}": event_code}

events_use = events[events[:, 2] == event_code]
if len(events_use) == 0:
    raise RuntimeError(f"No events found for code {event_code} (unexpected).")

raw = raw0.copy()
raw.pick("eeg", exclude="bads")
raw.resample(256, verbose=False)
sfreq = raw.info["sfreq"]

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

epochs_data = epochs.get_data()
np.save(os.path.join(RESULTS_DIR, "epochs_data.npy"), epochs_data)
np.save(os.path.join(RESULTS_DIR, "channel_names.npy"), np.array(epochs.ch_names, dtype=object))

# Save filtered data and labels for classification
np.save(os.path.join(RESULTS_DIR, "filtered_data.npy"), epochs_data)

# Create labels: alternating target (1) and non-target (0) based on event structure
# For real P300 experiments, you'd use actual stimulus labels
labels = np.zeros(len(epochs_data))
labels[::2] = 1  # Mark every other trial as target (P300)
np.save(os.path.join(RESULTS_DIR, "labels.npy"), labels)

evoked = epochs.average()
mne.write_evokeds(os.path.join(RESULTS_DIR, f"evoked_event_{event_code}-ave.fif"), evoked, overwrite=True)

plot_chs = evoked.ch_names[:min(8, len(evoked.ch_names))]
evoked_plot = evoked.copy().pick(plot_chs)

times_ms = evoked_plot.times * 1000.0
data = evoked_plot.data

ep_data = epochs.copy().pick(plot_chs).get_data()
sem = ep_data.std(axis=0) / np.sqrt(ep_data.shape[0]) if ep_data.shape[0] >= 2 else None

n_plot = min(4, len(plot_chs))
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle(
    f"ERP - Event code {event_code}\n"
    "Epochs: -200..800ms | Baseline: -200..0ms | Filter: 0.5-30 Hz",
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

if raw.get_montage() is None:
    raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
    evoked.set_montage("standard_1020")

topo_times = [0.300, 0.450, 0.600]
fig_topo = evoked.plot_topomap(times=topo_times, ch_type="eeg", show=False)
topo_path = os.path.join(FIGURES_DIR, f"erp_event_{event_code}_topomaps.png")
fig_topo.savefig(topo_path, dpi=300, bbox_inches="tight")
plt.close(fig_topo)

print(f"\nPreprocessing complete. Results saved to: {RESULTS_DIR}")