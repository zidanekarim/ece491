#!/usr/bin/env python3
import sys
import time
import select
import threading
import numpy as np
from collections import deque

# =====================================================================
# 1. RADIO & SEQUENCE CONFIGURATION
# =====================================================================
CENTER_FREQ = 2.45e9   # 2.45 GHz
SAMPLE_RATE = 5e6      # 5 MS/s (lower rate = zero USB drops/underflows on B210)
TX_GAIN     = 65.0     # TX gain (dB)
RX_GAIN     = 40.0     # RX gain (dB)
PRINT_INTERVAL_S = 0.5  # Two status lines per second, independent of RX speed
CALIBRATION_SECONDS = 2.0
REFLECTION_MIN_CHANGE = 0.00075  # Normalized CIR change floor; lower = more sensitive
REFLECTION_NOISE_SIGMAS = 2.5

N_SEQ       = 1024     # Zadoff-Chu sequence length
ROOT_U      = 25       # Coprime with N_SEQ

n = np.arange(N_SEQ)
tx_seq = (0.7 * np.exp(-1j * np.pi * ROOT_U * n * (n + 1) / N_SEQ)).astype(np.complex64)
TX_FFT_CONJ = np.conj(np.fft.fft(tx_seq))

# 32x tile (32,768 samples) so TX thread has a deep buffer and never underflows
TX_BUFFER = np.tile(tx_seq, 32)


# tx worker
stop_signal = threading.Event()

def tx_worker(tx_streamer):
    md = uhd.types.TXMetadata()
    md.start_of_burst = True
    md.end_of_burst = False
    md.has_time_spec = False  

    while not stop_signal.is_set():
        tx_streamer.send(TX_BUFFER, md, timeout=1.0)
        md.start_of_burst = False

    md.end_of_burst = True
    tx_streamer.send(np.zeros(1, dtype=np.complex64), md, timeout=0.1)

# USB data chunk size correction: UHD rx_streamer.recv() may return arbitrary chunk sizes, so we need to buffer and pop exact multiples of N_SEQ for correlation.
class ExactFrameStream:
    """Reads exact multiples of N_SEQ samples from UHD rx_streamer without gaps."""
    def __init__(self, rx_streamer, chunk_len):
        self.rx_streamer = rx_streamer
        self.chunk_len = chunk_len
        self.md = uhd.types.RXMetadata()
        self.recv_buf = np.zeros(4096, dtype=np.complex64)
        self.ring = np.zeros(0, dtype=np.complex64)

    def read_aligned_frame(self):
        while len(self.ring) < self.chunk_len:
            n_rx = self.rx_streamer.recv(self.recv_buf, self.md, timeout=0.5)
            if self.md.error_code == uhd.types.RXMetadataErrorCode.overflow:
                # If USB overflowed, sample alignment jumped -> notify caller
                self.ring = np.zeros(0, dtype=np.complex64)
                return None, True
            if n_rx > 0:
                self.ring = np.concatenate((self.ring, self.recv_buf[:n_rx]))

        n_avail_frames = len(self.ring) // self.chunk_len
        frame = self.ring[(n_avail_frames - 1) * self.chunk_len : n_avail_frames * self.chunk_len]
        self.ring = self.ring[n_avail_frames * self.chunk_len :]
        return frame, False

# Channel Impulse Response (CIR) feature extraction: peak power, phase, SNR, and peak bin index
def extract_cir_features(rx_block, ref_bin=None):
    cir = np.fft.ifft(np.fft.fft(rx_block) * TX_FFT_CONJ) / N_SEQ
    cir_pwr = np.abs(cir) ** 2

    if ref_bin is None:
        peak_bin = int(np.argmax(cir_pwr))
    else:
        # Search +/- 4 bins around locked LoS bin
        search_bins = [(ref_bin + k) % N_SEQ for k in range(-4, 5)]
        peak_bin = search_bins[int(np.argmax(cir_pwr[search_bins]))]

    peak_val = cir[peak_bin]
    peak_power = float(np.abs(peak_val) ** 2)
    peak_phase = float(np.angle(peak_val))

    # Mask out main lobe (+/- 3 bins) to compute background/multipath power
    mask = np.ones(N_SEQ, dtype=bool)
    for k in range(-3, 4):
        mask[(peak_bin + k) % N_SEQ] = False

    # Use mean off-peak power in dB (Peak-to-OffPeak Ratio / Inverse SNR)
    mean_offpeak_pwr = float(np.mean(cir_pwr[mask]))
    snr_db = 10.0 * np.log10((peak_power + 1e-15) / (mean_offpeak_pwr + 1e-15))

    # Align delay and remove common phase/gain changes from direct coupling.
    # Keep the nearby bins too: short-range echoes need not form separate peaks.
    profile = np.roll(cir, -peak_bin) / (peak_val if abs(peak_val) > 1e-15 else 1e-15)
    return np.array([peak_power, peak_phase, snr_db, peak_bin]), profile


def reflection_change(profile, baseline_profile):
    return float(np.linalg.norm(profile - baseline_profile) /
                 max(np.linalg.norm(baseline_profile), 1e-15))


def calibrate_reflections(profiles):
    baseline_profile = np.mean(profiles, axis=0)
    changes = np.array([reflection_change(p, baseline_profile) for p in profiles])
    threshold = max(REFLECTION_MIN_CHANGE,
                    float(np.mean(changes) + REFLECTION_NOISE_SIGMAS * np.std(changes)))
    return baseline_profile, threshold


def radio_main():
    global uhd
    import uhd
    print("[*] Initializing USRP B210...")
    usrp = uhd.usrp.MultiUSRP("type=b200")

    usrp.set_tx_subdev_spec(uhd.usrp.SubdevSpec("A:A"))
    usrp.set_rx_subdev_spec(uhd.usrp.SubdevSpec("A:B"))

    usrp.set_clock_source("internal")
    usrp.set_tx_rate(SAMPLE_RATE, 0)
    usrp.set_rx_rate(SAMPLE_RATE, 0)

    tune_req = uhd.types.TuneRequest(CENTER_FREQ)
    usrp.set_tx_freq(tune_req, 0)
    usrp.set_rx_freq(tune_req, 0)

    usrp.set_rx_agc(False, 0)
    usrp.set_tx_gain(TX_GAIN, 0)
    usrp.set_rx_gain(RX_GAIN, 0)
    usrp.set_tx_antenna("TX/RX", 0)
    usrp.set_rx_antenna("TX/RX", 0)

    time.sleep(1.0)

    st_args = uhd.usrp.StreamArgs("fc32", "sc16")
    st_args.channels = [0]
    tx_streamer = usrp.get_tx_stream(st_args)
    rx_streamer = usrp.get_rx_stream(st_args)

    # Start continuous TX thread first
    tx_thread = threading.Thread(target=tx_worker, args=(tx_streamer,), daemon=True)
    tx_thread.start()
    time.sleep(0.2)  # Ensure TX is actively radiating before RX starts

    # Start continuous RX stream
    stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    stream_cmd.stream_now = True
    rx_streamer.issue_stream_cmd(stream_cmd)

    reader = ExactFrameStream(rx_streamer, N_SEQ)

    history = deque(maxlen=20)
    profile_history = deque(maxlen=20)
    calib_buffer = []
    calib_profiles = []
    baseline_profile = None
    baseline = None
    learned_materials = {}
    warmup = 0
    last_print = time.monotonic()
    calibration_start = time.monotonic()
    calibration_frames = 0
    relock_peak = False

    print("\n[*] B210 Streaming Active.")
    print("[*] Commands: 'c' + Enter = Recalibrate Empty | 'l <name>' + Enter = Learn Material\n")

    try:
        while True:
            rx_frame, overflowed = reader.read_aligned_frame()
            if overflowed:
                history.clear()
                profile_history.clear()
                relock_peak = True
                if baseline is None:
                    calib_buffer.clear()
                    calib_profiles.clear()
                    calibration_frames = 0
                    calibration_start = time.monotonic()
                continue

            if warmup < 40:
                warmup += 1
                if warmup == 40:
                    print("[*] Hardware settled. Keep zone EMPTY to lock baseline...")
                continue

            ref_bin = int(baseline[3]) if baseline is not None and not relock_peak else None
            feats, profile = extract_cir_features(rx_frame, ref_bin=ref_bin)
            if relock_peak and baseline is not None:
                baseline[3] = feats[3]
            relock_peak = False
            history.append(feats)
            profile_history.append(profile)

            if len(history) < 20:
                continue

            h = np.array(history)
            mean_pwr = float(np.mean(h[:, 0]))
            mean_phi = float(np.angle(np.mean(np.exp(1j * h[:, 1]))))
            mean_snr = float(np.mean(h[:, 2]))
            med_bin  = float(np.median(h[:, 3]))

            pwr_db_std = float(np.std(10.0 * np.log10(h[:, 0] + 1e-15)))
            smoothed = np.array([mean_pwr, mean_phi, mean_snr, med_bin])
            mean_profile = np.mean(profile_history, axis=0)

            if baseline is None:
                # Use separate 20-frame windows to measure empty-room variation.
                calibration_frames += 1
                if calibration_frames % 20:
                    continue
                calib_buffer.append(smoothed)
                calib_profiles.append(mean_profile)
                if len(calib_buffer) >= 30 and time.monotonic() - calibration_start >= CALIBRATION_SECONDS:
                    cb = np.array(calib_buffer)
                    baseline = np.array([
                        np.mean(cb[:, 0]),
                        np.angle(np.mean(np.exp(1j * cb[:, 1]))),
                        np.mean(cb[:, 2]),
                        np.round(np.median(cb[:, 3]))
                    ])
                    baseline_profile, reflection_threshold = calibrate_reflections(calib_profiles)
                    print(f"[+] Empty Baseline Locked @ Bin {int(baseline[3])} | "
                          f"Empty SNR: {baseline[2]:.1f} dB | "
                          f"Reflection threshold: {100 * reflection_threshold:.2f}%")
                continue

            # Deltas relative to Empty Air
            dP_dB = 10.0 * np.log10((mean_pwr + 1e-15) / (baseline[0] + 1e-15))
            dPhi_deg = float(np.degrees(np.angle(np.exp(1j * (mean_phi - baseline[1])))))
            # Multipath/scattering drops the Peak-to-Sidelobe SNR (dSNR_dB)
            dSNR_dB = mean_snr - baseline[2]
            reflection_delta = reflection_change(mean_profile, baseline_profile)
            reflection_detected = reflection_delta > reflection_threshold

            delta_vec = np.array([dP_dB, dPhi_deg, dSNR_dB])

            # Check keyboard input (non-blocking, checked every iteration)
            if select.select([sys.stdin], [], [], 0.0)[0]:
                cmd = sys.stdin.readline().strip()
                if cmd == "c":
                    calib_buffer.clear()
                    calib_profiles.clear()
                    history.clear()
                    profile_history.clear()
                    baseline = None
                    baseline_profile = None
                    calibration_frames = 0
                    calibration_start = time.monotonic()
                    print("\n[*] Recalibrating Empty Air baseline...")
                    continue
                elif cmd.startswith("l "):
                    name = cmd[2:].strip().upper()
                    learned_materials[name] = delta_vec.copy()
                    print(f"\n[+] Saved '{name}': dP={dP_dB:+.2f}dB, dPhi={dPhi_deg:+.1f}deg, dSNR={dSNR_dB:+.2f}dB")

            now = time.monotonic()
            if now - last_print >= PRINT_INTERVAL_S:
                last_print = now
                # State & Material Classification
                if pwr_db_std > 0.35:
                    status = ">>> MOTION / SETTLING <<<"
                elif abs(dP_dB) < 0.3 and abs(dPhi_deg) < 3.0 and abs(dSNR_dB) < 0.375 and not reflection_detected:
                    status = "EMPTY (AIR)"
                elif learned_materials:
                    weights = np.array([1.5, 0.25, 1.0])
                    best_name = min(
                        learned_materials.keys(),
                        key=lambda k: np.linalg.norm(
                            np.array([
                                dP_dB - learned_materials[k][0],
                                np.degrees(np.angle(np.exp(1j * np.radians(dPhi_deg - learned_materials[k][1])))),
                                dSNR_dB - learned_materials[k][2]
                            ]) * weights
                        )
                    )
                    status = f"DETECTED: {best_name}"
                elif reflection_detected:
                    status = "OBJECT PRESENT (REFLECTION CHANGE)"
                elif dP_dB < -5.0 or dP_dB > 1.2 or abs(dSNR_dB) > 2.5:
                    status = "METAL / CONDUCTOR"
                elif dP_dB < -1.2 and abs(dPhi_deg) > 8.0:
                    status = "WATER / LIQUID"
                elif abs(dP_dB) <= 1.2 and abs(dPhi_deg) > 4.0:
                    status = "PLASTIC / WOOD / DIELECTRIC"
                else:
                    status = "OBJECT PRESENT"

                print(f"Bin:{int(med_bin):4d} | SNR:{mean_snr:4.1f}dB | "
                      f"dP:{dP_dB:+6.2f}dB | dPhi:{dPhi_deg:+6.1f}deg | "
                      f"dSNR:{dSNR_dB:+5.2f}dB | "
                      f"Refl:{100 * reflection_delta:5.2f}%/{100 * reflection_threshold:.2f}% | {status}")

    except KeyboardInterrupt:
        print("\n[*] Stopping stream...")
    finally:
        stop_signal.set()
        stream_cmd = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
        rx_streamer.issue_stream_cmd(stream_cmd)
        tx_thread.join(timeout=1.0)


# Experiment recording and plotting (radio processing above is copied from newer_correlation.py).
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
FIELDS = ["script", "condition", "elapsed_s", "bin", "snr_db", "dp_db",
          "dphi_deg", "dsnr_db", "reflection_pct", "threshold_pct", "status"]
NUMBER = r"[+-]?\d+(?:\.\d+)?"
MEASUREMENT = re.compile(
    rf"Bin:\s*(?P<bin>\d+)\s*\|\s*SNR:\s*(?P<snr_db>{NUMBER})dB\s*\|\s*"
    rf"dP:\s*(?P<dp_db>{NUMBER})dB\s*\|\s*dPhi:\s*(?P<dphi_deg>{NUMBER})deg\s*\|\s*"
    rf"dSNR:\s*(?P<dsnr_db>{NUMBER})dB\s*\|\s*"
    rf"(?:Refl:\s*(?P<reflection_pct>{NUMBER})%/(?P<threshold_pct>{NUMBER})%\s*\|\s*)?"
    r"(?P<status>.+)"
)


def stop_process(process):
    """Give UHD's finally block time to stop streaming before starting another run."""
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise RuntimeError("Radio script did not stop cleanly; comparison stopped.")


def wait_for(process, duration):
    deadline = time.monotonic() + duration
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Radio script exited early (code {process.returncode}); see raw log.")
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))


def run_trial(script, duration, baseline_timeout, output, writer, csv_file, settle_seconds=2.0):
    input(f"\n[{script.name}] Remove both objects; keep the antennas fixed. Press Enter to start: ")
    ready = threading.Event()
    state_lock = threading.Lock()
    state = {"condition": None, "start": 0.0, "count": 0}
    reader_errors = []
    raw_path = output / f"{script.stem}.log"
    process = subprocess.Popen(
        [sys.executable, "-u", str(script), "--radio"], cwd=script.parent,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", bufsize=1, start_new_session=True,
    )
    started = time.monotonic()

    def read_output():
        try:
            with raw_path.open("w", buffering=1) as log:
                for line in process.stdout:
                    now = time.monotonic()
                    with state_lock:
                        condition = state["condition"]
                        log.write(f"[{now - started:9.3f}s {condition or 'setup'}] {line}")
                        match = MEASUREMENT.search(line)
                        if match and condition:
                            writer.writerow({"script": script.stem, "condition": condition,
                                             "elapsed_s": f"{now - state['start']:.6f}",
                                             **{k: v or "" for k, v in match.groupdict().items()}})
                            state["count"] += 1
                        if "Empty Baseline Locked" in line:
                            ready.set()
        except Exception as exc:
            reader_errors.append(str(exc))
            ready.set()

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    counts = {}
    try:
        print("Waiting for the empty baseline...")
        deadline = time.monotonic() + baseline_timeout
        while not ready.wait(0.1):
            if process.poll() is not None:
                raise RuntimeError(f"{script.name} exited before calibration; see {raw_path}")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Calibration timed out; see {raw_path}")
        if reader_errors:
            raise RuntimeError(reader_errors[0])
        for condition in ("baseline", "object1", "object2"):
            if condition == "object1":
                input("Place ONLY object 1 at the test position, then press Enter: ")
            elif condition == "object2":
                input("Remove object 1 and place ONLY object 2 at the same position, then press Enter: ")
            print(f"Settling for {settle_seconds:g} seconds; step back and keep the setup still...")
            wait_for(process, settle_seconds)
            print(f"Recording {condition}: {duration:g} seconds...")
            with state_lock:
                state.update(condition=condition, start=time.monotonic(), count=0)
            wait_for(process, duration)
            with state_lock:
                state["condition"] = None
                counts[condition] = state["count"]
                csv_file.flush()
            if reader_errors:
                raise RuntimeError(reader_errors[0])
            if not counts[condition]:
                raise RuntimeError(f"No measurements for {condition}; see {raw_path}")
            print(f"Saved {counts[condition]} measurements.")
    finally:
        with state_lock:
            state["condition"] = None
        try:
            stop_process(process)
        finally:
            reader.join(timeout=3)
            process.stdin.close()
            process.stdout.close()
            csv_file.flush()
    return {"script": str(script), "counts": counts, "returncode": process.returncode}


def make_plots(output):
    # Radio capture itself uses only the standard library; plotting is optional.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output / "measurements.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        print("No measurements available to plot.")
        return
    scripts = list(dict.fromkeys(row["script"] for row in rows))
    metrics = [("dp_db", "Power change (dB)"), ("dphi_deg", "Phase change (deg)"),
               ("dsnr_db", "SNR change (dB)"), ("reflection_pct", "Reflection change (%)")]
    fig, axes = plt.subplots(4, len(scripts), squeeze=False,
                             figsize=(5 * len(scripts), 11), sharex=True)
    summary = []
    for col, script in enumerate(scripts):
        axes[0, col].set_title(script)
        for row_index, (metric, label) in enumerate(metrics):
            ax = axes[row_index, col]
            plotted = False
            for condition, color in (("baseline", "tab:blue"), ("object1", "tab:orange"), ("object2", "tab:green")):
                subset = [r for r in rows if r["script"] == script and
                          r["condition"] == condition and r[metric] != ""]
                if not subset:
                    continue
                # One-second means give the different console print rates equal time bins.
                buckets = {}
                for item in subset:
                    buckets.setdefault(math.floor(float(item["elapsed_s"])), []).append(float(item[metric]))
                seconds = sorted(buckets)
                ax.plot([s + 0.5 for s in seconds],
                        [statistics.mean(buckets[s]) for s in seconds],
                        label=condition, color=color)
                values = [float(item[metric]) for item in subset]
                summary.append({"script": script, "condition": condition, "metric": metric,
                                "samples": len(values), "mean": statistics.mean(values),
                                "std": statistics.pstdev(values), "min": min(values), "max": max(values)})
                if metric == "reflection_pct" and condition == "baseline":
                    ax.axhline(float(subset[0]["threshold_pct"]), color=color,
                               linestyle=":", label="Shared reflection threshold")
                plotted = True
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
            if plotted:
                ax.legend(fontsize=8)
            else:
                ax.text(0.5, 0.5, "Not reported by this script", ha="center", transform=ax.transAxes)
            if row_index == 3:
                ax.set_xlabel("Seconds since condition recording started")
    fig.suptitle("Baseline vs object 1 vs object 2 — one-second means; setup excluded")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output / "comparison.png", dpi=160)
    fig.savefig(output / "comparison.svg")
    plt.close(fig)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Plots and summary saved in {output}")


def experiment_main():
    parser = argparse.ArgumentParser(description="Record baseline, object 1, and object 2 using one newer_correlation detector and one empty calibration.")
    parser.add_argument("--duration", type=float, default=20, help="Recording seconds per condition (default: 20)")
    parser.add_argument("--settle-seconds", type=float, default=2, help="Unrecorded settling time after each prompt (default: 2)")
    parser.add_argument("--baseline-timeout", type=float, default=30)
    parser.add_argument("--output", type=Path, help="New output directory")
    parser.add_argument("--notes", default="", help="Object descriptions, distance, and setup notes")
    parser.add_argument("--plot-only", type=Path, metavar="RESULTS_DIR")
    parser.add_argument("--radio", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.radio:
        radio_main()
        return 0
    if args.plot_only:
        make_plots(args.plot_only.resolve())
        return 0
    for name in ("duration", "baseline_timeout", "settle_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (name != "settle_seconds" and value == 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and {'nonnegative' if name == 'settle_seconds' else 'positive'}")
    script = Path(__file__).resolve()
    output = (args.output or ROOT / "dual_object_runs" /
              datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_snapshot.py").write_bytes(script.read_bytes())
    metadata = {"started_utc": datetime.now(timezone.utc).isoformat(),
                "seconds_per_condition": args.duration, "settle_seconds": args.settle_seconds,
                "conditions": ["baseline", "object1", "object2"],
                "notes": args.notes, "python": sys.executable, "script": str(script),
                "shared_empty_calibration": True, "trial": None, "error": None}
    print(f"Results: {output}\nKeep the antennas fixed. Test the objects separately at the same marked position.")
    result = 0
    try:
        with (output / "measurements.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            metadata["trial"] = run_trial(script, args.duration, args.baseline_timeout,
                                           output, writer, handle, args.settle_seconds)
    except (KeyboardInterrupt, EOFError):
        metadata["error"] = "Interrupted by user or input closed"
        result = 1
    except Exception as exc:
        metadata["error"] = str(exc)
        result = 1
    finally:
        (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if metadata["error"]:
        print(metadata["error"], file=sys.stderr)
    try:
        make_plots(output)
    except ImportError:
        print("CSV and logs saved. Install matplotlib to generate plots, then use --plot-only.")
    return result


if __name__ == "__main__":
    raise SystemExit(experiment_main())
