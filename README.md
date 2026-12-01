# HapticGen Perceptual Compiler & Mechanoreceptor Critic

A zero-dependency Python 3.8+ prototype addressing key engineering and perceptual research gaps identified in **"HapticGen: Generative Text-to-Vibration Model for Streamlining Haptic Design"** (Sung, John, Yoon, & Seifi, CHI ’25).

## Research Gaps Addressed

1. **Objective Perceptual Evaluation (Section 9.3):** Implements `analyze_wav()`, an exact Goertzel DFT mechanoreceptor critic that checks compliance with HapticGen's **-10.0 dBFS** perceptibility floor, evaluates crest factor and transient punchiness, and quantifies spectral coupling across human **Meissner (30–80 Hz)** and **Pacinian (150–300 Hz, centered at 220 Hz)** mechanoreceptor channels.
2. **Deterministic Multi-Event & Transition Control (Sections 8.3 & 9.3):** Implements `compile_sequence()`, a sample-accurate temporal sequencer supporting exact impact counts (`3x gunshot_impact`), millisecond pauses (`pause:220ms`), and continuous/stepped intensity-speed transitions (`footsteps_transition:fast_strong->slow_weak`, `fade_rumble`).
3. **Cross-Actuator Physics Transpilation (Section 9.2):** Implements `transpile_actuator()` and target profiles for:
   - `quest_vca`: Meta Quest Voice Coil Actuator (`220 Hz` wideband carrier).
   - `mobile_lra`: Smartphone Linear Resonant Actuator (`170 Hz` resonant carrier + crisp decay).
   - `wearable_erm`: Wearable Eccentric Rotating Mass motor (`110 Hz` carrier + initial 28–30 ms spin-up overdrive pulse to overcome motor inertia).

## Signal Specification

All generated and transpiled `.wav` files strictly match HapticGen's native format (Sections 5.1.3 & 7.4):
- **Sample Rate:** `8,000 Hz`
- **Channels:** `1` (Mono)
- **Bit Depth / Encoding:** `8-bit unsigned PCM` (`sampwidth=1`, range `0..255` centered at `128`)
- **Loudness Normalization:** Soft-knee peak limiting (`-0.42 dBFS` peak ceiling) paired with RMS target normalization (`> -10.0 dBFS`) to ensure perceptual salience without 8-bit quantization clipping.

## Usage

### 1. Run the 4-Scenario Validation Suite
Generates four `.wav` files in `demo_outputs/` and prints latency + JSON perceptual diagnostics:
```bash
python hapticgen_perceptual_compiler.py --demo
```

Generated artifacts:
- `demo_outputs/blade_battle_vca.wav` (`RMS: -8.79 dBFS`, `Perceptible: True`)
- `demo_outputs/three_gunshots_vca.wav` (`RMS: -9.36 dBFS`, `Perceptible: True`)
- `demo_outputs/footsteps_transition_lra.wav` (`RMS: -9.43 dBFS`, `Perceptible: True`)
- `demo_outputs/impact_wearable_erm.wav` (`RMS: -7.92 dBFS`, `Perceptible: True`)

### 2. Analyze Any 8 kHz 8-Bit Mono WAV File
```bash
python hapticgen_perceptual_compiler.py --analyze demo_outputs/three_gunshots_vca.wav
```

### 3. Compile a Custom Multi-Event Sequence
```bash
python hapticgen_perceptual_compiler.py \
  --sequence "3x gunshot_impact | pause:220ms | 1x sharp_impact" \
  --actuator quest_vca \
  --out demo_outputs/three_gunshots_vca.wav
```

### 4. Transpile an Existing Waveform Across Actuators
```bash
python hapticgen_perceptual_compiler.py \
  --transpile demo_outputs/blade_battle_vca.wav \
  --actuator wearable_erm \
  --out demo_outputs/blade_battle_erm.wav
```

## Sample JSON Output (`--analyze`)

```json
{
  "file": "demo_outputs/three_gunshots_vca.wav",
  "format": {
    "sample_rate_hz": 8000,
    "channels": 1,
    "bit_depth": 8,
    "encoding": "unsigned_pcm_centered_128"
  },
  "duration_ms": 855.0,
  "rms_dbfs": -9.36,
  "active_rms_dbfs": -5.48,
  "peak_dbfs": -0.42,
  "perceptibility_floor_dbfs": -10.0,
  "is_perceptible": true,
  "crest_factor": 2.801,
  "transient_punchiness": 72.18,
  "mechanoreceptor_energy_pct": {
    "meissner_30_80_hz": 3.14,
    "pacinian_150_300_hz": 95.92,
    "upper_harmonics_gt_300_hz": 0.94,
    "dominant_carrier_hz": 220.0
  },
  "perceptual_quality_score_heuristic_proxy": 82.8,
  "score_disclaimer": "Engineering heuristic proxy combining RMS loudness, mechanoreceptor band energy, and crest dynamics; not a substitute for human psychophysical user studies.",
  "diagnostics": [
    "PASS: Signal RMS (-9.36 dBFS) exceeds HapticGen -10.0 dBFS perceptibility floor.",
    "PASS: Clean 8-bit dynamic headroom (peak -0.42 dBFS).",
    "Pacinian-dominant spectral coupling (95.92% in 150-300 Hz, peak near 220 Hz) suited for crisp vibrotactile cues."
  ]
}
```

## Scope & Caveats
- **Heuristic Quality Proxy:** `perceptual_quality_score_heuristic_proxy` is a deterministic DSP engineering proxy combining RMS loudness, mechanoreceptor band energy, and transient crest dynamics. It should be paired with human psychophysical testing for final user-facing tuning.
- **Actuator Transfer Functions:** LRA and ERM physical models approximate resonant frequency shifts, damping, and spin-up inertia in software; real hardware deployments should calibrate drive voltage and back-EMF braking parameters against specific actuator datasheets.
