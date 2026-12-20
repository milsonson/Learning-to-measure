"""Zero-training recording spectra and reading distributions on the fixed panel."""

from collections import defaultdict
import csv
import json
from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import subprocess

import numpy as np
from scipy.signal import welch
from scipy.stats import rankdata


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def between(a, b):
    return (rankdata(np.r_[a, b])[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def spectrum_audit(data, output):
    fft, sr = (data["geometry"][k] for k in ("n_fft", "sr"))
    hz = np.fft.rfftfreq(fft, 1 / sr)
    curves = defaultdict(list)
    for start in range(0, len(data["ids"]), 128):
        indices = slice(start, start + 128)
        x = data["x"][indices].float()
        mask = data["fit_mask"][indices, :, None]
        mean = ((x * mask).sum(1) / mask.sum(1)).cpu().numpy()
        for i, spectrum in enumerate(mean, start):
            rid = data["recording_ids"][i]
            curves[rid].append(spectrum / spectrum[hz >= 8000].sum())

    def probe(entry):
        if not probe_path:
            return {}
        proc = subprocess.run([probe_path, "-v", "error", "-select_streams", "a:0", "-show_entries",
                               "stream=codec_name,sample_rate,bit_rate,channels", "-of", "json", entry["source_path"]],
                              capture_output=True, text=True, encoding="utf-8", timeout=20, check=False)
        streams = json.loads(proc.stdout).get("streams", []) if proc.returncode == 0 else []
        return streams[0] if streams else {}

    inventory = data["device_inventory"]["recordings"]
    probe_path = shutil.which("ffprobe")
    with ThreadPoolExecutor(max_workers=6) as pool:
        source_headers = dict(zip(inventory, pool.map(probe, inventory.values())))
    curve_band = (hz >= 8000) & (hz <= 18000)
    rows, outputs = [], {}
    for rid, individual in sorted(curves.items()):
        date, shape, thickness, _ = rid.split("_")
        spectrum = np.mean(individual, axis=0)
        db = 10 * np.log10(np.maximum(spectrum, 1e-14))
        before = spectrum[(hz >= 13500) & (hz < 14000)].mean()
        after = spectrum[(hz >= 14000) & (hz < 14500)].mean()
        header = source_headers[rid]
        rows.append({"recording": rid, "device": inventory[rid]["device"], "shape": shape, "thickness": thickness,
                     "date": date, "n_clips": len(individual), "codec": header.get("codec_name", ""),
                     "source_sample_rate": header.get("sample_rate", ""), "source_bitrate": header.get("bit_rate", ""),
                     "energy_gt14_share_8_to_nyquist": float(spectrum[hz > 14000].sum()),
                     "slope_db_per_khz_8_18": float(np.polyfit(hz[curve_band] / 1000, db[curve_band], 1)[0]),
                     "step_at_14khz_db": float(10 * np.log10(max(after, 1e-14) / max(before, 1e-14)))})
        outputs[rid] = db[curve_band].round(4).tolist()
    save_rows(output / "逐录音谱指标.csv", rows)
    (output / "逐录音平均谱.json").write_text(json.dumps(
        {"frequency_hz": hz[curve_band].tolist(), "curves_db": outputs}, ensure_ascii=False), encoding="utf-8")
    return rows


def readings_audit(data, root, output):
    lookup = {}
    for r, key, device in zip(data["records"], data["recording_ids"], data["devices"]):
        alias = r.get("recording", r["sample_id"].rsplit("_e", 1)[0])
        lookup[alias, r["shape"], r["label"]] = (device, key)
    groups = defaultdict(dict)
    with (root / "diagnostics" / "readings_by_recording.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            device, key = lookup[row["recording"], row["shape"], row["thickness"]]
            level = "holdout" if row["split"] == "test" else "other_shapes"
            fit = row["holdout"], row["seed"], row["version"], level, row["shape"]
            groups[fit, row["thickness"], device][key] = [
                float(row[f"median_{kind}_{i}"]) for kind in ("decay", "level") for i in range(1, 5)]
    rows = []
    for fit, label, device in sorted(groups):
        if device == "A" and (fit, label, "B") in groups:
            a, b = [np.array(list(groups[fit, label, unit].values())) for unit in ("A", "B")]
            contrasts = [("device_order", label, "A_vs_B", a, b)]
        else:
            contrasts = []
        if label == "0.8" and (fit, "1.0", device) in groups:
            a, b = [np.array(list(groups[fit, y, device].values())) for y in ("1.0", "0.8")]
            contrasts.append(("class_order", "1.0_vs_0.8", device, a, b))
        for contrast, target, unit, a, b in contrasts:
            for i, feature in enumerate(("decay_1", "decay_2", "decay_3", "decay_4", "level_1", "level_2", "level_3", "level_4")):
                probability = float(between(a[:, i], b[:, i]))
                rows.append(dict(zip(("holdout", "seed", "frontend", "split", "shape"), fit),
                                 contrast=contrast, target=target, device=unit, feature=feature,
                                 left_recordings=len(a), right_recordings=len(b),
                                 rank_probability=probability, rank_overlap=1 - abs(2 * probability - 1),
                                 median_difference=float(np.median(a[:, i]) - np.median(b[:, i]))))
    save_rows(output / "读数设备与厚度对照.csv", rows)
    return rows


def run_audits(data, root):
    output = root / "diagnostics" / "device"
    output.mkdir(exist_ok=True, parents=True)
    spectra = spectrum_audit(data, output)
    readings = readings_audit(data, root, output)
    print(f"Device audit: {len(spectra)} recording spectra, {len(readings)} contrasts across eight readings", flush=True)


def local_step(frequency_khz, spectrum, f):
    left = spectrum[..., (frequency_khz >= f - .5) & (frequency_khz < f)].mean(axis=-1)
    right = spectrum[..., (frequency_khz >= f) & (frequency_khz < f + .5)].mean(axis=-1)
    return 10 * np.log10(np.maximum(right, 1e-30) / np.maximum(left, 1e-30))


def confirm_codec(root):
    output = root / "diagnostics" / "device"
    spectra = json.loads((output / "逐录音平均谱.json").read_text(encoding="utf-8"))
    panel = json.loads((root / "评测清单.json").read_text(encoding="utf-8"))
    inventory = json.loads((root / "录音设备清单.json").read_text(encoding="utf-8"))["recordings"]
    with (output / "逐录音谱指标.csv").open(encoding="utf-8-sig", newline="") as stream:
        details = list(csv.DictReader(stream))
    frequency = np.asarray(spectra["frequency_hz"]) / 1000
    steps = []
    for device in ("A", "B"):
        ids = [r["recording"] for r in details if r["device"] == device]
        values = 10 ** (np.asarray([spectra["curves_db"][rid] for rid in ids]) / 10)
        for f in np.arange(14, 17.51, .125):
            jump = local_step(frequency, values, f)
            steps.append({"device": device, "frequency_khz": f, "median_step_db": np.median(jump),
                          "n_drop_gt10_db": int((jump < -10).sum()), "n_recordings": len(ids)})
    save_rows(output / "高频阶跃扫频.csv", steps)

    times = defaultdict(list)
    for clip in panel["rows"]:
        m = re.search(r"_e\d+_([0-9]+(?:\.[0-9]+)?)s$", clip["sample_id"])
        if m:
            times[clip["recording"]].append(float(m[1]))
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to check the original audio captures")

    def measure(row):
        rid = row["recording"]
        rate = int(row["source_sample_rate"])
        locations = sorted(times[rid])
        chosen = [locations[int(i)] for i in np.linspace(0, len(locations) - 1, min(2, len(locations)))]
        curves = []
        for time in chosen:
            proc = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-ss", f"{max(0, time - .04):.3f}", "-i",
                                   inventory[rid]["source_path"], "-t", "0.24", "-map", "0:a:0", "-ac", "1",
                                   "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
                                  capture_output=True, timeout=20, check=True)
            signal = np.frombuffer(proc.stdout, dtype="<f4")
            if len(signal) >= 1024:
                hz, values = welch(signal, rate, window="hann", nperseg=1024, noverlap=768)
                curves.append(values)
        if not curves:
            raise ValueError(f"No valid source windows for {rid}")
        spectrum = np.mean(curves, axis=0)
        return {"recording": rid, "device": row["device"], "codec": row["codec"], "n_windows": len(curves),
                "step_15_75_db": float(local_step(hz / 1000, spectrum, 15.75)),
                "step_17_db": float(local_step(hz / 1000, spectrum, 17.0))}

    with ThreadPoolExecutor(max_workers=6) as pool:
        raw = list(pool.map(measure, details))
    save_rows(output / "原录音边缘复核.csv", raw)
    print(f"Completed source-level spectral edge audit for {len(raw)} original recordings", flush=True)
