# BNI Member Recognition

Recognises members through the camera, welcomes them by voice with applause, and shows
a live dashboard. After the welcome, a grid of everyone present appears.

## Run (Windows)

```
git clone https://github.com/manishpolishetty51-pixel/Drone-Detect.git
cd Drone-Detect
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python face_demo.py
```

The first run downloads the voice model (about 77 MB) by itself. Without internet or
a sound device the app still runs, silently or with the Windows voice.

Keys: `F` full screen, `M` mute, `T` test audio, `R` reload members.json, `Q` quit.
Optional: `python face_demo.py 1` uses the second camera, or give a video file path.

## Adding people

1. Put one clear, front-facing photo per member in `people/` (`.jpg`, `.jpeg` or `.png`).
   The file name without extension is the member's key, e.g. `Sri Ram.jpeg`.
2. Optionally describe them in `members.json` using the same key
   (see `members.example.json`): `full_name`, `company`, `role`, `profession`, `first_name`.
   `full_name` is shown on screen; `first_name` (or the first word of `full_name`) is spoken.
3. Restart the app after adding photos. Edits to `members.json` reload live (or press `R`).

## Settings

`audio_settings.json` controls the voice: `piper_model`, `piper_speaker` (e.g. `p251`,
an Indian-English speaker), `piper_length_scale` (lower = faster), `piper_noise_scale` and
`piper_noise_w` (higher = more natural variation), `cooldown_seconds` (0 = greet every arrival).
Grid and animation timings are constants at the top of `dashboard.py`.

## Privacy

`people/` and `members.json` contain real members' photos and details. Keep the repository
private unless every member has agreed to publish them.
