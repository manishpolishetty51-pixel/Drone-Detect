"""Offline welcome audio: Windows SAPI speech + applause bed, mixed live.

Everything runs on background threads; the camera/dashboard loop only calls
welcome() / test() / the volume setters, which return immediately.
"""
import base64
import hashlib
import json
import queue
import subprocess
import threading
import time
import urllib.request
import wave
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

try:
    import sounddevice as sd
except Exception:  # missing package or no PortAudio: audio simply stays disabled
    sd = None

HERE = Path(__file__).parent
SR = 44100
AUDIO_DIR = HERE / "assets" / "audio"
APPLAUSE_FILE = AUDIO_DIR / "applause.wav"  # generated default; applause.mp3/.ogg/.flac there take priority
AUDIO_TYPES = (".mp3", ".wav", ".ogg", ".flac")
CACHE_DIR = HERE / "audio_cache"
SETTINGS_FILE = HERE / "audio_settings.json"
TTS_SCRIPT = HERE / "tts_worker.ps1"
PREFERRED_VOICES = ["Microsoft David Desktop", "Microsoft Mark", "Microsoft Guy", "Microsoft Zira Desktop"]

DEFAULTS = {
    "muted": False,
    "voice_volume": 0.9,        # 0..1
    "background_volume": 0.6,   # 0..1
    "cooldown_seconds": 0,      # 0 = welcome every arrival, even a quick return (seconds to wait before re-welcoming)
    "applause_seconds": 4.0,    # applause stays at full level this long, then fades out
    "fade_seconds": 1.5,        # ...over this long (fully quiet after roughly 5-6 s)
    "voice": "",                # force a specific installed Windows (SAPI) voice name
    "engine": "auto",           # auto = Piper voice if a model is present, else Windows voice; or "piper" / "sapi"
    "piper_model": "",          # path to a Piper .onnx voice; empty = first .onnx in assets/voices/
    "piper_length_scale": 1.1,  # >1 speaks slower and weightier, <1 faster
    "piper_speaker": "",        # multi-speaker Piper voice: speaker name (e.g. "p251") or number
    "piper_noise_scale": 0.667, # higher = more natural variation in tone, lower = flatter / more robotic
    "piper_noise_w": 0.8,       # higher = more natural rhythm and timing
    "piper_pitch": 0.95,        # <1 deeper, >1 higher (simple resample; 1.0 = unchanged)
    "sapi_rate": "-18%",        # Windows voice: slower, measured delivery (e.g. "-30%" .. "+20%")
    "sapi_pitch": "-25%",       # Windows voice: lower pitch
    "voice_depth": 0.6,         # 0..1 extra weight: slightly deeper resonance and low-end warmth (0 = off)
}
DUCK_LEVEL = 0.6  # background level while the voice is speaking, so the voice stays clearly on top


def read_wav(path):
    """Mono float32 samples at SR from a PCM WAV file (16/24/32-bit)."""
    with wave.open(str(path), "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width == 2:
        data = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 4:
        data = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        data = (np.where(v >= 1 << 23, v - (1 << 24), v)).astype(np.float32) / 8388608
    else:
        raise ValueError(f"unsupported WAV sample width {width}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if rate != SR and len(data) > 1:
        x = np.linspace(0, len(data) - 1, int(len(data) * SR / rate))
        data = np.interp(x, np.arange(len(data)), data).astype(np.float32)
    return data


def read_audio(path):
    """Mono float32 samples at SR from WAV, MP3, OGG or FLAC (non-WAV needs: pip install soundfile)."""
    path = Path(path)
    if path.suffix.lower() == ".wav":
        return read_wav(path)
    try:
        import soundfile as sf
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        data = data.mean(axis=1)
    except ImportError:
        try:
            import miniaudio
            dec = miniaudio.decode_file(str(path), output_format=miniaudio.SampleFormat.FLOAT32, nchannels=1, sample_rate=SR)
            return np.asarray(dec.samples, dtype=np.float32)
        except ImportError:
            raise RuntimeError(f"cannot read {path.name}: run  pip install soundfile  (adds MP3/OGG/FLAC support)")
    if rate != SR and len(data) > 1:
        x = np.linspace(0, len(data) - 1, int(len(data) * SR / rate))
        data = np.interp(x, np.arange(len(data)), data).astype(np.float32)
    return data


def find_applause():
    """Your own applause file wins (mp3 > ogg > flac > wav); otherwise the generated default."""
    for ext in (".mp3", ".ogg", ".flac", ".wav"):
        for f in sorted(AUDIO_DIR.glob(f"applause*{ext}")):
            if f.name != APPLAUSE_FILE.name or ext == ".wav":
                return f
    return APPLAUSE_FILE


def polish_voice(data, warmth=0.0):
    """Light studio treatment: trim silence, remove rumble, add presence, gentle compression and room."""
    lead = int(np.argmax(np.abs(data) > 0.01))
    data = data[max(lead - int(0.02 * SR), 0):]
    tail = len(data) - int(np.argmax(np.abs(data[::-1]) > 0.01))  # trim trailing silence too
    data = data[:min(tail + int(0.05 * SR), len(data))]
    n = len(data) + int(0.3 * SR)  # room for the reverb tail
    spec = np.fft.rfft(data, n)
    f = np.fft.rfftfreq(n, 1 / SR)
    curve = np.clip((f - 60) / 80, 0, 1)                       # high-pass below ~100 Hz
    curve *= 1 + 0.35 * np.exp(-((f - 3200) / 1400) ** 2)     # presence lift for clarity
    curve *= 1 + 1.2 * warmth * np.exp(-((f - 180) / 120) ** 2)  # chest warmth for a deeper, fuller voice
    curve *= 1 - 0.30 * np.clip((f - 7000) / 3000, 0, 1)      # tame harsh sibilance
    data = np.fft.irfft(spec * curve, n)
    rng = np.random.default_rng(3)
    ir = rng.standard_normal(int(0.3 * SR)) * np.exp(-np.arange(int(0.3 * SR)) / (0.07 * SR))
    ir[0] = 0
    wet = np.fft.irfft(np.fft.rfft(data, n + len(ir)) * np.fft.rfft(ir, n + len(ir)))[:n]
    data = data + 0.06 * wet / (np.abs(ir).sum() / 8 + 1e-9)
    data = np.tanh(data / (np.abs(data).max() + 1e-9) * 1.8) / np.tanh(1.8)  # soft compression
    data = data / (np.abs(data).max() + 1e-9) * 0.92
    data[:int(0.008 * SR)] *= np.linspace(0, 1, int(0.008 * SR))
    data[-int(0.12 * SR):] *= np.linspace(1, 0, int(0.12 * SR))
    return data.astype(np.float32)


def fetch_voice(model):
    """Download a Piper voice (and its .json) from the public piper-voices collection when it is missing.
    The file name decides what is fetched, e.g. en_GB-vctk-medium.onnx -> en/en_GB/vctk/medium/."""
    parts = model.stem.split("-")
    if len(parts) < 3:
        return False
    lang, voice, quality = parts[0], "-".join(parts[1:-1]), parts[-1]
    base = (f"https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            f"{lang.split('_')[0]}/{lang}/{voice}/{quality}/{model.stem}")
    try:
        model.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".onnx.json", ".onnx"):
            target = model.parent / (model.stem + suffix)
            if target.exists():
                continue
            print(f"Downloading voice file {target.name} (first run only)...")
            tmp = target.with_name(target.name + ".part")
            urllib.request.urlretrieve(base + suffix, tmp)
            tmp.replace(target)
        return True
    except Exception as err:
        print("Could not download the voice, using the Windows voice instead:", err)
        return False


class Speech:
    """Offline speech through a long-lived PowerShell/System.Speech helper, with a WAV cache."""

    def __init__(self, voice="", cfg=None):
        self.voice = voice
        self.cfg = cfg or DEFAULTS
        self.piper = None
        self.piper_name = ""
        self.label = "Windows voice"
        self._init_piper()
        self.proc = None
        self.lines = queue.Queue()
        self.lock = threading.Lock()
        self.failures = 0
        self.voice_name = ""
        self.closed = False
        CACHE_DIR.mkdir(exist_ok=True)

    def _init_piper(self):
        """Load a local Piper voice if configured and present; otherwise stay on the Windows voice."""
        engine = self.cfg.get("engine", "auto")
        if engine == "sapi":
            return
        model = Path(self.cfg.get("piper_model") or "") if self.cfg.get("piper_model") else None
        if model is not None and not model.is_absolute():
            model = HERE / model          # relative paths in audio_settings.json are relative to the project folder
        if model is not None and not model.exists():
            fetch_voice(model)
        if model is None:
            found = sorted((HERE / "assets" / "voices").glob("*.onnx"))
            model = found[0] if found else None
        if model is None or not model.exists():
            if engine == "piper":
                print("Piper voice not found: put a .onnx voice (and its .onnx.json) in assets/voices/")
            return
        try:
            from piper import PiperVoice
            self.speaker_id = self._speaker_id(model)
            self.piper = PiperVoice.load(str(model))
            self.piper_name = model.stem
            self.label = f"Piper voice ({model.stem})"
        except Exception as err:
            print("Piper unavailable, using the Windows voice:", err)

    def _speaker_id(self, model):
        """Number of the configured speaker in a multi-speaker voice (None for single-speaker voices)."""
        want = str(self.cfg.get("piper_speaker", "")).strip()
        if not want:
            return None
        if want.isdigit():
            return int(want)
        try:
            with open(str(model) + ".json", encoding="utf-8") as f:
                return json.load(f).get("speaker_id_map", {}).get(want)
        except (OSError, ValueError):
            return None

    def _piper_wav(self, text, out):
        ls = float(self.cfg.get("piper_length_scale", 1.1))
        try:
            from piper import SynthesisConfig
            with wave.open(str(out), "wb") as wf:
                self.piper.synthesize_wav(text, wf, syn_config=SynthesisConfig(
                    speaker_id=getattr(self, "speaker_id", None), length_scale=ls,
                    noise_scale=float(self.cfg.get("piper_noise_scale", 0.667)),
                    noise_w_scale=float(self.cfg.get("piper_noise_w", 0.8))))
        except (ImportError, AttributeError, TypeError):  # older piper-tts API
            with wave.open(str(out), "wb") as wf:
                self.piper.synthesize(text, wf)

    def _start(self):
        self.proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(TTS_SCRIPT)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.lines = queue.Queue()
        threading.Thread(target=lambda p=self.proc, q=self.lines: [q.put(l.strip()) for l in p.stdout],
                         daemon=True).start()
        if self.lines.get(timeout=20) != "READY":
            raise RuntimeError("speech helper did not start")

    def _ssml(self, text, voice):
        rate, pitch = escape(str(self.cfg.get("sapi_rate", "-18%"))), escape(str(self.cfg.get("sapi_pitch", "-25%")))
        inner = (f'<prosody rate="{rate}" pitch="{pitch}" volume="loud">Welcome,<break time="220ms"/>'
                 f'<emphasis level="moderate">{escape(text)}</emphasis>!</prosody>')
        if voice:
            inner = f'<voice name="{escape(voice)}">{inner}</voice>'
        return ('<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
                + inner + "</speak>")

    def _request(self, ssml, out):
        req = json.dumps({"out": str(out), "ssml": base64.b64encode(ssml.encode("utf-8")).decode()})
        self.proc.stdin.write(req + "\n")
        self.proc.stdin.flush()
        return self.lines.get(timeout=25)

    def render(self, first_name):
        """Samples (mono float32, SR) for 'Welcome, <first_name>!', or None if speech is unavailable."""
        voice = self.voice
        engine = (f"piper:{self.piper_name}:{getattr(self, 'speaker_id', None)}:{self.cfg.get('piper_length_scale')}"
                  f":{self.cfg.get('piper_noise_scale')}:{self.cfg.get('piper_noise_w')}" if self.piper
                  else f"sapi2:{self.cfg.get('sapi_rate')}:{self.cfg.get('sapi_pitch')}")
        key = hashlib.sha1(f"{engine}|{voice}|{first_name}".encode("utf-8")).hexdigest()[:16]
        path = CACHE_DIR / f"{key}.wav"
        with self.lock:
            if not path.exists() and self.piper:
                try:
                    tmp = path.with_suffix(".part.wav")
                    self._piper_wav(f"Welcome, {first_name}!", tmp)
                    tmp.replace(path)
                except Exception as err:
                    print("Piper synthesis failed, using the Windows voice:", err)
                    self.piper, self.label = None, "Windows voice"
                    return self.render(first_name) if not self.closed else None
            if not path.exists():
                if self.failures >= 3 or self.closed:
                    return None
                try:
                    if self.proc is None or self.proc.poll() is not None:
                        self._start()
                    tmp = path.with_suffix(".part.wav")
                    reply = self._request(self._ssml(first_name, voice or self._pick_voice()), tmp)
                    if reply != "OK" and (voice or self.voice_name):  # retry with the system default voice
                        reply = self._request(self._ssml(first_name, ""), tmp)
                    if reply != "OK":
                        raise RuntimeError(reply)
                    tmp.replace(path)
                    self.failures = 0
                except Exception as err:
                    if self.closed:
                        return None
                    self.failures += 1
                    print("Speech unavailable:", err)
                    self._kill()
                    return None
            try:
                data = read_wav(path)
            except Exception as err:
                print("Bad cached speech file:", err)
                path.unlink(missing_ok=True)
                return None
        if self.piper:  # optional deepening for a more "announcer" tone
            pitch = float(self.cfg.get("piper_pitch", 1.0))
            if 0.7 <= pitch <= 1.3 and abs(pitch - 1) > 0.005:
                data = np.interp(np.arange(0, len(data) - 1, pitch), np.arange(len(data)), data).astype(np.float32)
        depth = min(max(float(self.cfg.get("voice_depth", 0.0)), 0.0), 1.0)
        if depth > 0:  # lower the whole voice a little (also deepens the timbre), then add warmth in the polish
            step = 1 - 0.08 * depth
            data = np.interp(np.arange(0, len(data) - 1, step), np.arange(len(data)), data).astype(np.float32)
        return polish_voice(data, depth)

    def _pick_voice(self):
        if not self.voice_name:
            self.voice_name = PREFERRED_VOICES[0]
        return self.voice_name

    def close(self):
        self.closed = True  # stops any background synthesis cleanly
        self._kill()

    def _kill(self):
        p, self.proc = self.proc, None
        if p and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(2)
            except Exception:
                p.kill()


class AudioManager:
    def __init__(self):
        self.s = dict(DEFAULTS)
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                saved = json.load(f)
            for k, v in DEFAULTS.items():
                sv = saved.get(k)
                if isinstance(v, bool):
                    ok = isinstance(sv, bool)
                elif isinstance(v, (int, float)):
                    ok = isinstance(sv, (int, float)) and not isinstance(sv, bool)
                else:
                    ok = isinstance(sv, str)
                if ok:
                    self.s[k] = sv
        except (OSError, ValueError):
            pass
        self.available = False
        self.status = "Audio starting…"
        self.queue = queue.Queue()
        self.queued = set()
        self.last_welcome = {}
        self.speech = Speech(self.s["voice"], self.s)
        self.speech_ok = TTS_SCRIPT.exists()
        self.bg = None
        self._voice = None
        self._vpos = 0
        self._bgpos = 0
        self._bgstate = "off"   # off | on | fade
        self._bggain = 0.0
        self._duck = 1.0
        self._bg_started = 0.0
        self._stop = False
        self._lock = threading.Lock()
        self._load_applause()
        self._open_stream()
        threading.Thread(target=self._director, daemon=True).start()

    # ---------------------------------------------------------------- setup
    def _load_applause(self):
        try:
            src = find_applause()
            if not src.exists():
                import make_audio_assets
                make_audio_assets.generate()
            try:
                bg = read_audio(src)
            except Exception as err:  # unreadable custom file: fall back to the generated applause
                print("Could not use", src.name, "-", err)
                if not APPLAUSE_FILE.exists():
                    import make_audio_assets
                    make_audio_assets.generate()
                bg = read_wav(APPLAUSE_FILE)
            # applause is spiky, so level it by RMS and soft-limit the peaks to make it properly audible
            self.bg = np.tanh(bg / (np.sqrt((bg ** 2).mean()) + 1e-9) * 0.13).astype(np.float32)
        except Exception as err:
            self.bg = None
            print("Applause audio unavailable:", err)

    def _open_stream(self):
        self.stream = None
        if sd is None:
            self.status = "Audio unavailable (sounddevice not installed) - silent mode"
            return
        try:
            sd.query_devices(kind="output")
            self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32", callback=self._callback, blocksize=1024)
            self.stream.start()
            self.available = True
            self._set_ready()
        except Exception as err:
            self.available = False
            self.stream = None
            self.status = "No audio output device - silent mode"
            print("Audio output unavailable:", err)

    def _set_ready(self):
        parts = ["Audio ready", self.speech.label]
        if self.bg is None:
            parts.append("applause file missing")
        if not self.speech_ok:
            parts.append("speech helper missing")
        self.status = " · ".join(parts)

    # ---------------------------------------------------------------- settings
    @property
    def busy(self):
        """True while a welcome is queued, being spoken, or the applause is still playing."""
        return (not self.queue.empty()) or bool(self.queued) or self._voice is not None or self._bgstate != "off"

    @property
    def muted(self):
        return self.s["muted"]

    @property
    def voice_volume(self):
        return self.s["voice_volume"]

    @property
    def background_volume(self):
        return self.s["background_volume"]

    def set_muted(self, on):
        self.s["muted"] = bool(on)
        self.save()

    def set_voice_volume(self, v):
        self.s["voice_volume"] = float(min(max(v, 0.0), 1.0))

    def set_background_volume(self, v):
        self.s["background_volume"] = float(min(max(v, 0.0), 1.0))

    def save(self):
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.s, f, indent=2)
        except OSError as err:
            print("Could not save audio settings:", err)

    # ---------------------------------------------------------------- requests
    def welcome(self, key, first_name, now=None):
        """Queue 'Welcome, <first_name>!' once per encounter, honouring mute and the cooldown."""
        now = time.time() if now is None else now
        if not self.available or self.muted or not first_name:
            return False
        if now - self.last_welcome.get(key, -1e9) < self.s["cooldown_seconds"]:
            return False
        if first_name in self.queued:
            return False
        self.last_welcome[key] = now
        self._enqueue(first_name)
        return True

    def test(self, name="Guest"):
        """Preview the full welcome experience for `name` (ignores the cooldown)."""
        if not self.available:
            return False
        if self.muted:
            self.status = "Muted - unmute to test the audio"
            return False
        self._enqueue(name or "Guest")
        return True

    def prewarm(self, names):
        """Synthesize and cache names in the background so welcomes start instantly."""
        if not self.speech_ok:
            return
        threading.Thread(target=lambda: [self.speech.render(n) for n in dict.fromkeys(names)], daemon=True).start()

    def _enqueue(self, name):
        self.queued.add(name)
        self.queue.put(name)

    # ---------------------------------------------------------------- audio thread
    def _callback(self, out, frames, _time, _status):
        mono = np.zeros(frames, np.float32)
        gain_v = 0.0 if self.muted else self.voice_volume
        gain_b = 0.0 if self.muted else self.background_volume
        voice = self._voice
        if voice is not None:
            n = min(frames, len(voice) - self._vpos)
            mono[:n] += voice[self._vpos:self._vpos + n] * gain_v
            self._vpos += n
            if self._vpos >= len(voice):
                self._voice = None
        bg = self.bg
        if self._bgstate != "off" and bg is not None:
            idx = (self._bgpos + np.arange(frames)) % len(bg)
            self._bgpos = (self._bgpos + frames) % len(bg)
            if self._bgstate == "on":
                step = 1 / (0.55 * SR)  # applause swells in gently
            else:
                step = -1 / (max(self.s["fade_seconds"], 0.2) * SR)
            g = np.clip(self._bggain + step * np.arange(1, frames + 1), 0.0, 1.0)
            self._bggain = float(g[-1])
            target = DUCK_LEVEL if self._voice is not None else 1.0
            self._duck += (target - self._duck) * min(1.0, frames / SR / 0.12)
            g = g * g * (3 - 2 * g)  # smoothstep: soft start and soft tail
            mono += bg[idx] * g.astype(np.float32) * gain_b * self._duck
            if self._bgstate == "fade" and self._bggain <= 0.0:
                self._bgstate = "off"
        np.clip(mono, -1.0, 1.0, out=mono)
        out[:, 0] = mono
        out[:, 1] = mono

    def _start_applause(self):
        if self.bg is None:
            return
        with self._lock:
            if self._bgstate != "on":
                if self._bgstate == "off":
                    self._bgpos, self._bggain, self._bg_started = 0, 0.0, time.time()
                self._bgstate = "on"

    def _wait_voice_done(self, timeout):
        end = time.time() + timeout
        while self._voice is not None and time.time() < end and not self._stop:
            time.sleep(0.02)

    def _director(self):
        while not self._stop:
            try:
                name = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self._announce(name)
            except Exception as err:  # audio problems must never reach the UI loop
                print("Audio error:", err)
            finally:
                self.queued.discard(name)
            if self.queue.empty() and not self._stop:
                self._fade_when_due()

    def _announce(self, name):
        if self.stream is not None and not self.stream.active:
            self._open_stream()  # device may have been unplugged and returned
        if not self.available:
            return
        self.status = f"Welcoming {name}…"
        samples = self.speech.render(name) if self.speech_ok else None
        if samples is None and self.speech_ok:
            self.status = "Speech engine unavailable - applause only"
        if samples is not None:
            self._vpos = 0
            self._voice = samples
            # the welcome comes first; the applause rises just as the name ends
            end = time.time() + len(samples) / SR + 2
            while (self._voice is not None and len(samples) - self._vpos > 0.55 * SR
                   and time.time() < end and not self._stop):
                time.sleep(0.01)
        self._start_applause()
        if samples is not None:
            self._wait_voice_done(len(samples) / SR + 2)

    def _fade_when_due(self):
        if self._bgstate == "off":
            self._set_ready()
            return
        due = max(self._bg_started + self.s["applause_seconds"], time.time() + 1.0)
        while time.time() < due and not self._stop:
            if not self.queue.empty():
                return  # more members arrived: keep the applause going
            time.sleep(0.05)
        self._bgstate = "fade"
        end = time.time() + self.s["fade_seconds"] + 0.3
        while self._bgstate == "fade" and time.time() < end and self.queue.empty() and not self._stop:
            time.sleep(0.05)
        self._set_ready()

    def close(self):
        self._stop = True
        self.save()
        try:
            if self.stream is not None:
                self.stream.stop()
                self.stream.close()
        except Exception:
            pass
        self.speech.close()
