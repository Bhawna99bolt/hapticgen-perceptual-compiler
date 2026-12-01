# Copyright (c) 2026 Bhawna Ahirwar
# Licensed under the MIT License. See LICENSE file in the project root.

import argparse
import json
import math
import os
import re
import struct
import time
import wave

SAMPLE_RATE = 8000
CHANNELS = 1
SAMPWIDTH = 1
BASE_CARRIER_HZ = 220.0
PERCEPTIBILITY_FLOOR_DBFS = -10.0
TARGET_RMS_DBFS = -7.2
CLIP_LIMIT = 0.96


def ensure_parent_dir(file_path):
    parent = os.path.dirname(os.path.abspath(file_path))
    if not parent:
        return
    if os.path.exists(parent) and not os.path.isdir(parent):
        raise RuntimeError(
            f"Cannot create directory '{parent}' because a regular file with that name already exists. "
            f"Please remove or rename '{parent}' and try again."
        )
    os.makedirs(parent, exist_ok=True)


def ensure_dir(dir_path):
    if os.path.exists(dir_path) and not os.path.isdir(dir_path):
        raise RuntimeError(
            f"Cannot create directory '{dir_path}' because a regular file with that name already exists. "
            f"Please remove or rename '{dir_path}' and try again."
        )
    os.makedirs(dir_path, exist_ok=True)


def read_wav_mono_8bit(wav_path):
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")
    with wave.open(wav_path, "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if channels != 1 or sampwidth != 1 or framerate != SAMPLE_RATE:
        raise ValueError(
            f"Expected 8000 Hz mono 8-bit unsigned PCM WAV, got "
            f"{framerate} Hz, {channels} ch, {sampwidth * 8}-bit."
        )

    samples = [(b - 128) / 128.0 for b in raw]
    return samples


def write_wav_mono_8bit(wav_path, samples):
    ensure_parent_dir(wav_path)
    out_bytes = bytearray(len(samples))
    for i, x in enumerate(samples):
        if x > 1.0:
            x = 1.0
        elif x < -1.0:
            x = -1.0
        val = int(round(x * 127.0 + 128.0))
        if val < 0:
            val = 0
        elif val > 255:
            val = 255
        out_bytes[i] = val

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPWIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(out_bytes))


def compute_rms_and_peak(samples):
    if not samples:
        return -120.0, -120.0, 0.0, 0.0
    sq_sum = 0.0
    peak = 0.0
    for x in samples:
        ax = abs(x)
        if ax > peak:
            peak = ax
        sq_sum += x * x
    rms = math.sqrt(sq_sum / len(samples))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    return rms_dbfs, peak_dbfs, rms, peak


def compute_active_rms(samples, threshold=0.04):
    active = [x for x in samples if abs(x) >= threshold]
    if not active:
        rms_dbfs, _, _, _ = compute_rms_and_peak(samples)
        return rms_dbfs
    sq_sum = sum(x * x for x in active)
    rms = math.sqrt(sq_sum / len(active))
    return 20.0 * math.log10(max(rms, 1e-9))


def normalize_to_perceptible_target(samples, target_rms_dbfs=TARGET_RMS_DBFS, clip_limit=CLIP_LIMIT):
    if not samples:
        return samples
    _, _, rms, _ = compute_rms_and_peak(samples)
    if rms < 1e-7:
        return samples

    target_rms = 10.0 ** (target_rms_dbfs / 20.0)
    gain = target_rms / rms

    scaled = [x * gain for x in samples]
    new_peak = max(abs(x) for x in scaled)
    if new_peak > clip_limit:
        knee = 0.72
        range_avail = clip_limit - knee
        compressed = []
        for x in scaled:
            ax = abs(x)
            if ax <= knee:
                compressed.append(x)
            else:
                excess = ax - knee
                mapped = knee + range_avail * math.tanh(excess / max(range_avail, 1e-6))
                compressed.append(math.copysign(mapped, x))
        scaled = compressed

        _, _, post_rms, post_peak = compute_rms_and_peak(scaled)
        if post_rms < 10.0 ** (-8.5 / 20.0) and post_peak > 1e-6:
            makeup = min((10.0 ** (-8.0 / 20.0)) / post_rms, clip_limit / post_peak)
            if makeup > 1.0:
                scaled = [x * makeup for x in scaled]

    return scaled


def goertzel_power(samples, target_freq, sample_rate=SAMPLE_RATE):
    n = len(samples)
    if n == 0:
        return 0.0
    k = int(0.5 + (n * target_freq) / sample_rate)
    omega = (2.0 * math.pi * k) / n
    cosine = math.cos(omega)
    coeff = 2.0 * cosine
    q0 = 0.0
    q1 = 0.0
    q2 = 0.0
    for x in samples:
        q0 = coeff * q1 - q2 + x
        q2 = q1
        q1 = q0
    power = q1 * q1 + q2 * q2 - q1 * q2 * coeff
    return max(power, 0.0) / (n * n)


def analyze_wav(wav_path):
    samples = read_wav_mono_8bit(wav_path)
    n = len(samples)
    duration_ms = round((n / SAMPLE_RATE) * 1000.0, 2)

    rms_dbfs, peak_dbfs, rms_lin, peak_lin = compute_rms_and_peak(samples)
    active_rms_dbfs = compute_active_rms(samples)
    is_perceptible = bool(rms_dbfs >= PERCEPTIBILITY_FLOOR_DBFS)

    crest_factor = round(peak_lin / max(rms_lin, 1e-9), 3)

    frame_size = 80  # 10 ms frames at 8 kHz
    frame_energies = []
    for i in range(0, n, frame_size):
        chunk = samples[i : i + frame_size]
        if chunk:
            e = math.sqrt(sum(x * x for x in chunk) / len(chunk))
            frame_energies.append(e)

    max_rise = 0.0
    for i in range(1, len(frame_energies)):
        rise = frame_energies[i] - frame_energies[i - 1]
        if rise > max_rise:
            max_rise = rise

    transient_punchiness = round(min(100.0, (crest_factor - 1.0) * 18.0 + max_rise * 55.0), 2)

    meissner_freqs = [30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    pacinian_freqs = [150.0, 170.0, 195.0, 220.0, 245.0, 270.0, 300.0]
    high_freqs = [350.0, 450.0, 600.0]

    meissner_raw = sum(goertzel_power(samples, f) for f in meissner_freqs)
    pacinian_raw = sum(goertzel_power(samples, f) for f in pacinian_freqs)
    high_raw = sum(goertzel_power(samples, f) for f in high_freqs)
    total_band = max(meissner_raw + pacinian_raw + high_raw, 1e-12)

    meissner_pct = round((meissner_raw / total_band) * 100.0, 2)
    pacinian_pct = round((pacinian_raw / total_band) * 100.0, 2)
    out_of_band_pct = round((high_raw / total_band) * 100.0, 2)

    probe_freqs = [35.0, 50.0, 70.0, 90.0, 110.0, 140.0, 170.0, 200.0, 220.0, 250.0, 280.0]
    dominant_hz = max(probe_freqs, key=lambda f: goertzel_power(samples, f))

    loudness_score = max(0.0, min(40.0, (rms_dbfs + 20.0) * 2.8))
    pacinian_coupling_score = min(35.0, (pacinian_pct / 100.0) * 40.0 + (meissner_pct / 100.0) * 18.0)
    headroom_penalty = 10.0 if peak_lin >= 0.995 else 0.0
    dynamic_score = min(25.0, transient_punchiness * 0.25)
    heuristic_score = round(
        max(0.0, min(100.0, loudness_score + pacinian_coupling_score + dynamic_score - headroom_penalty)), 1
    )

    diagnostics = []
    if is_perceptible:
        diagnostics.append(
            f"PASS: Signal RMS ({round(rms_dbfs, 2)} dBFS) exceeds HapticGen -10.0 dBFS perceptibility floor."
        )
    else:
        diagnostics.append(
            f"WARN: Weak haptic signal ({round(rms_dbfs, 2)} dBFS < -10.0 dBFS floor); risk of imperceptible vibration."
        )

    if peak_lin >= 0.995:
        diagnostics.append("WARN: Peak approaches 0 dBFS 8-bit boundary; minor quantization saturation possible.")
    else:
        diagnostics.append(f"PASS: Clean 8-bit dynamic headroom (peak {round(peak_dbfs, 2)} dBFS).")

    if pacinian_pct >= meissner_pct:
        diagnostics.append(
            f"Pacinian-dominant spectral coupling ({pacinian_pct}% in 150-300 Hz, peak near {int(dominant_hz)} Hz) suited for crisp vibrotactile cues."
        )
    else:
        diagnostics.append(
            f"Meissner-dominant spectral coupling ({meissner_pct}% in 30-80 Hz, peak near {int(dominant_hz)} Hz) suited for low-frequency flutter/rumble."
        )

    return {
        "file": wav_path,
        "format": {
            "sample_rate_hz": SAMPLE_RATE,
            "channels": CHANNELS,
            "bit_depth": 8,
            "encoding": "unsigned_pcm_centered_128",
        },
        "duration_ms": duration_ms,
        "rms_dbfs": round(rms_dbfs, 2),
        "active_rms_dbfs": round(active_rms_dbfs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "perceptibility_floor_dbfs": PERCEPTIBILITY_FLOOR_DBFS,
        "is_perceptible": is_perceptible,
        "crest_factor": crest_factor,
        "transient_punchiness": transient_punchiness,
        "mechanoreceptor_energy_pct": {
            "meissner_30_80_hz": meissner_pct,
            "pacinian_150_300_hz": pacinian_pct,
            "upper_harmonics_gt_300_hz": out_of_band_pct,
            "dominant_carrier_hz": dominant_hz,
        },
        "perceptual_quality_score_heuristic_proxy": heuristic_score,
        "score_disclaimer": "Engineering heuristic proxy combining RMS loudness, mechanoreceptor band energy, and crest dynamics; not a substitute for human psychophysical user studies.",
        "diagnostics": diagnostics,
    }


def _actuator_params(actuator):
    act = actuator.strip().lower()
    if act == "quest_vca":
        return {
            "name": "quest_vca",
            "carrier_hz": 220.0,
            "sub_harmonic_ratio": 0.25,
            "transient_sharpness": 1.0,
            "spinup_boost": 0.0,
            "decay_scale": 1.0,
        }
    elif act == "mobile_lra":
        return {
            "name": "mobile_lra",
            "carrier_hz": 170.0,
            "sub_harmonic_ratio": 0.12,
            "transient_sharpness": 1.15,
            "spinup_boost": 0.0,
            "decay_scale": 0.88,
        }
    elif act == "wearable_erm":
        return {
            "name": "wearable_erm",
            "carrier_hz": 110.0,
            "sub_harmonic_ratio": 0.45,
            "transient_sharpness": 0.65,
            "spinup_boost": 0.35,
            "decay_scale": 1.35,
        }
    else:
        raise ValueError(
            f"Unsupported actuator '{actuator}'. Choose from: quest_vca, mobile_lra, wearable_erm."
        )


def _synth_impact(duration_ms, carrier_hz, amplitude, decay_rate, punch_mod, actuator_cfg):
    n = max(1, int(round((duration_ms / 1000.0) * SAMPLE_RATE)))
    out = [0.0] * n
    f0 = actuator_cfg["carrier_hz"] * (carrier_hz / BASE_CARRIER_HZ)
    sub_ratio = actuator_cfg["sub_harmonic_ratio"]
    sharp = actuator_cfg["transient_sharpness"]
    spinup = actuator_cfg["spinup_boost"]
    eff_decay = decay_rate / actuator_cfg["decay_scale"]

    attack_samples = max(1, int(0.004 * SAMPLE_RATE / max(sharp, 0.2)))
    spinup_samples = int(0.028 * SAMPLE_RATE)

    for i in range(n):
        t = i / SAMPLE_RATE
        if i < attack_samples:
            env = i / attack_samples
        else:
            env = math.exp(-eff_decay * (t - attack_samples / SAMPLE_RATE))

        if spinup > 0.0 and i < spinup_samples:
            overdrive = 1.0 + spinup * math.sin(math.pi * (i / spinup_samples))
            env *= overdrive

        inst_freq = f0 * (1.0 + punch_mod * math.exp(-38.0 * t))
        primary = math.sin(2.0 * math.pi * inst_freq * t)
        sub = math.sin(2.0 * math.pi * (f0 * 0.5) * t)
        meissner_tex = 0.22 * math.sin(2.0 * math.pi * 55.0 * t)

        sig = amplitude * env * (primary + sub_ratio * sub + meissner_tex)
        out[i] = sig

    return out


def _synth_pause(duration_ms):
    n = max(1, int(round((duration_ms / 1000.0) * SAMPLE_RATE)))
    return [0.0] * n


def _synth_transition(descriptor, actuator_cfg):
    desc = descriptor.lower().strip()
    is_footsteps = "footstep" in desc or "step" in desc

    start_amp = 0.92
    end_amp = 0.48
    start_gap_ms = 110.0
    end_gap_ms = 240.0
    steps = 6

    if "->" in desc:
        parts = desc.split(":")[-1].split("->")
        left = parts[0]
        right = parts[1] if len(parts) > 1 else ""

        if "weak" in left or "soft" in left or "low" in left:
            start_amp = 0.48
        elif "strong" in left or "hard" in left or "high" in left:
            start_amp = 0.96

        if "strong" in right or "hard" in right or "high" in right:
            end_amp = 0.96
        elif "weak" in right or "soft" in right or "low" in right:
            end_amp = 0.45

        if "slow" in left:
            start_gap_ms = 240.0
        elif "fast" in left:
            start_gap_ms = 95.0

        if "fast" in right:
            end_gap_ms = 95.0
        elif "slow" in right:
            end_gap_ms = 250.0
    elif "fade" in desc or "rumble" in desc:
        duration_ms = 650.0
        n = int((duration_ms / 1000.0) * SAMPLE_RATE)
        f0 = actuator_cfg["carrier_hz"]
        out = [0.0] * n
        for i in range(n):
            t = i / SAMPLE_RATE
            progress = i / max(1, n - 1)
            amp = 0.92 * (1.0 - 0.55 * progress)
            carrier = 0.72 * math.sin(2.0 * math.pi * f0 * t) + 0.42 * math.sin(2.0 * math.pi * 55.0 * t)
            out[i] = amp * carrier
        return out

    if not is_footsteps:
        steps = 5

    buf = []
    for s in range(steps):
        alpha = s / max(1, steps - 1)
        amp = start_amp + (end_amp - start_amp) * alpha
        gap_ms = start_gap_ms + (end_gap_ms - start_gap_ms) * alpha
        step_dur_ms = 68.0 if is_footsteps else 85.0
        pulse = _synth_impact(
            duration_ms=step_dur_ms,
            carrier_hz=195.0 if is_footsteps else 210.0,
            amplitude=amp,
            decay_rate=26.0,
            punch_mod=0.22,
            actuator_cfg=actuator_cfg,
        )
        buf.extend(pulse)
        if s < steps - 1:
            buf.extend(_synth_pause(gap_ms))
    return buf


def _render_event_token(token, actuator_cfg):
    tok = token.strip().lower()
    if not tok:
        return []

    if tok.startswith("pause:"):
        val_str = tok.split(":", 1)[1].strip()
        if val_str.endswith("ms"):
            ms = float(val_str[:-2])
        elif val_str.endswith("s"):
            ms = float(val_str[:-1]) * 1000.0
        else:
            ms = float(val_str)
        return _synth_pause(ms)

    if "transition" in tok or "->" in tok or "fade" in tok or "rumble" in tok:
        return _synth_transition(tok, actuator_cfg)

    count = 1
    event_name = tok
    m = re.match(r"^(\d+)\s*x\s+(.+)$", tok)
    if m:
        count = int(m.group(1))
        event_name = m.group(2).strip()

    if "gunshot" in event_name:
        dur_ms, carrier, amp, decay, punch, gap_ms = 95.0, 235.0, 1.0, 28.0, 0.42, 130.0
    elif "blade" in event_name or "clash" in event_name or "sword" in event_name:
        dur_ms, carrier, amp, decay, punch, gap_ms = 120.0, 250.0, 0.96, 20.0, 0.35, 110.0
    elif "heavy" in event_name or "thud" in event_name:
        dur_ms, carrier, amp, decay, punch, gap_ms = 140.0, 185.0, 1.0, 18.0, 0.25, 140.0
    else:
        dur_ms, carrier, amp, decay, punch, gap_ms = 90.0, 220.0, 0.95, 25.0, 0.30, 120.0

    buf = []
    for c in range(count):
        buf.extend(
            _synth_impact(
                duration_ms=dur_ms,
                carrier_hz=carrier,
                amplitude=amp,
                decay_rate=decay,
                punch_mod=punch,
                actuator_cfg=actuator_cfg,
            )
        )
        if c < count - 1:
            buf.extend(_synth_pause(gap_ms))
    return buf


def compile_sequence(script_str, actuator, out_path):
    t0 = time.perf_counter()
    actuator_cfg = _actuator_params(actuator)
    tokens = [t.strip() for t in script_str.split("|") if t.strip()]
    if not tokens:
        raise ValueError("Sequence script is empty. Provide pipe-separated tokens.")

    samples = []
    for tok in tokens:
        samples.extend(_render_event_token(tok, actuator_cfg))

    samples = normalize_to_perceptible_target(samples, target_rms_dbfs=TARGET_RMS_DBFS, clip_limit=CLIP_LIMIT)
    write_wav_mono_8bit(out_path, samples)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report = analyze_wav(out_path)
    report["compiler_metadata"] = {
        "script": script_str,
        "target_actuator": actuator_cfg["name"],
        "actuator_center_hz": actuator_cfg["carrier_hz"],
        "compiler_ms": elapsed_ms,
    }
    return report


def transpile_actuator(input_wav, actuator, out_path):
    t0 = time.perf_counter()
    samples = read_wav_mono_8bit(input_wav)
    actuator_cfg = _actuator_params(actuator)
    target_hz = actuator_cfg["carrier_hz"]
    sub_ratio = actuator_cfg["sub_harmonic_ratio"]
    spinup = actuator_cfg["spinup_boost"]

    env = [0.0] * len(samples)
    running = 0.0
    for i, x in enumerate(samples):
        ax = abs(x)
        running = 0.85 * running + 0.15 * ax
        env[i] = running

    max_env = max(env) if env else 1.0
    if max_env > 1e-6:
        env = [e / max_env for e in env]

    spinup_samples = int(0.030 * SAMPLE_RATE)
    out = [0.0] * len(samples)
    active_counter = 0

    for i, e in enumerate(env):
        if e > 0.05:
            active_counter += 1
        else:
            active_counter = 0

        eff_env = e
        if spinup > 0.0 and 0 < active_counter <= spinup_samples:
            eff_env *= 1.0 + spinup * math.sin(math.pi * (active_counter / spinup_samples))

        t = i / SAMPLE_RATE
        carrier = math.sin(2.0 * math.pi * target_hz * t) + sub_ratio * math.sin(2.0 * math.pi * (target_hz * 0.5) * t)
        out[i] = eff_env * carrier

    out = normalize_to_perceptible_target(out, target_rms_dbfs=TARGET_RMS_DBFS, clip_limit=CLIP_LIMIT)
    write_wav_mono_8bit(out_path, out)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    report = analyze_wav(out_path)
    report["transpiler_metadata"] = {
        "source_wav": input_wav,
        "target_actuator": actuator_cfg["name"],
        "actuator_center_hz": target_hz,
        "compiler_ms": elapsed_ms,
    }
    return report


def run_demo():
    ensure_dir("demo_outputs")
    scenarios = [
        {
            "name": "Blade Battle Clash (Meta Quest VCA)",
            "script": "2x blade_clash | pause:180ms | 1x heavy_impact",
            "actuator": "quest_vca",
            "out": os.path.join("demo_outputs", "blade_battle_vca.wav"),
        },
        {
            "name": "Three-Round Gunshot Burst (Meta Quest VCA)",
            "script": "3x gunshot_impact | pause:220ms | 1x sharp_impact",
            "actuator": "quest_vca",
            "out": os.path.join("demo_outputs", "three_gunshots_vca.wav"),
        },
        {
            "name": "Footsteps Intensity & Speed Transition (Smartphone LRA)",
            "script": "footsteps_transition:fast_strong->slow_weak",
            "actuator": "mobile_lra",
            "out": os.path.join("demo_outputs", "footsteps_transition_lra.wav"),
        },
        {
            "name": "Impact Alert with Inertia Overdrive (Wearable ERM)",
            "script": "2x sharp_impact | pause:200ms | fade_rumble",
            "actuator": "wearable_erm",
            "out": os.path.join("demo_outputs", "impact_wearable_erm.wav"),
        },
    ]

    results = []
    for sc in scenarios:
        rep = compile_sequence(sc["script"], sc["actuator"], sc["out"])
        rep["scenario"] = sc["name"]
        results.append(rep)

    summary = {
        "demo_suite": "HapticGen Perceptual Compiler & Mechanoreceptor Critic",
        "total_scenarios": len(results),
        "perceptible_pass_count": sum(1 for r in results if r["is_perceptible"]),
        "outputs": results,
    }
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(
        description="HapticGen Perceptual Compiler, Mechanoreceptor Critic & Cross-Actuator Transpiler"
    )
    parser.add_argument("--demo", action="store_true", help="Run 4 built-in validation scenarios into demo_outputs/")
    parser.add_argument("--analyze", type=str, help="Analyze an existing 8 kHz mono 8-bit PCM WAV file")
    parser.add_argument("--sequence", type=str, help="Pipe-separated deterministic haptic event script")
    parser.add_argument(
        "--actuator",
        type=str,
        default="quest_vca",
        choices=["quest_vca", "mobile_lra", "wearable_erm"],
        help="Target haptic actuator physics profile",
    )
    parser.add_argument("--transpile", type=str, help="Input 8 kHz mono 8-bit WAV to transpile to target actuator")
    parser.add_argument("--out", type=str, help="Output WAV file path")

    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.analyze:
        report = analyze_wav(args.analyze)
        print(json.dumps(report, indent=2))
    elif args.sequence:
        if not args.out:
            parser.error("--sequence requires --out <output_wav_path>")
        report = compile_sequence(args.sequence, args.actuator, args.out)
        print(json.dumps(report, indent=2))
    elif args.transpile:
        if not args.out:
            parser.error("--transpile requires --out <output_wav_path>")
        report = transpile_actuator(args.transpile, args.actuator, args.out)
        print(json.dumps(report, indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
