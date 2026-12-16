"""Simple member-recognition dashboard (OpenCV canvas + Pillow text)."""
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/Library/Fonts")]
FONT_FILES = {
    "sans": ["segoeui.ttf", "DejaVuSans.ttf"],
    "bold": ["segoeuib.ttf", "DejaVuSans-Bold.ttf"],
    "light": ["segoeuil.ttf", "segoeui.ttf", "DejaVuSans.ttf"],
    "italic": ["segoeuii.ttf", "DejaVuSans-Oblique.ttf"],
}

BG, CARD = (20, 24, 33), (31, 37, 50)
ACCENT, RED = (96, 165, 250), (207, 32, 48)
TEXT, MUTED, GREEN = (240, 243, 248), (148, 158, 178), (74, 205, 130)

VIDEO = (48, 150, 1216, 684)           # x, y, w, h of the camera area (16:9)
PANEL_X, PANEL_Y, PANEL_W = 1300, 150, 572
PORTRAIT_H, INFO_H = 520, 278   # live portrait and info block on the right side

# audio controls (canvas coordinates)
PANEL = (48, 858, 1216, 140)
BTN_MUTE, BTN_TEST = (72, 882, 180, 48), (268, 882, 180, 48)      # x, y, w, h
SLIDERS = {"voice": (540, 926, 300), "background": (900, 926, 300)}  # track x, y, width

CONFIRM_HITS = 3     # recognitions in a row before a card appears
GRACE = 6.0          # seconds out of view before an encounter ends
FADE_IN, FADE_OUT = 0.5, 0.4

_fonts = {}


def font(kind, size):
    key = (kind, size)
    if key not in _fonts:
        f = None
        for name in FONT_FILES[kind]:
            for d in FONT_DIRS:
                try:
                    f = ImageFont.truetype(str(d / name), size)
                    break
                except OSError:
                    continue
            if f:
                break
        _fonts[key] = f or ImageFont.load_default()
    return _fonts[key]


def wrap(draw, text, fnt, width):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=fnt) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + ([line] if line else [])


def fit(draw, text, fnt, width):
    if draw.textlength(text, font=fnt) <= width:
        return text
    while text and draw.textlength(text + "…", font=fnt) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def ease(t):
    t = max(0.0, min(1.0, t))
    return 1 - (1 - t) ** 3


def blend(canvas, bgr, alpha, x, y, opacity=1.0):
    """Alpha-composite a BGR patch (alpha: HxWx1 float 0..1) onto canvas, clipped."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x0 >= x1 or y0 >= y1 or opacity <= 0:
        return
    sub = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
    a = alpha[sub] * opacity
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (roi * (1 - a) + bgr[sub] * a).astype(np.uint8)


def to_patch(img):
    arr = np.asarray(img.convert("RGBA"))
    return arr[..., 2::-1].astype(np.float32), arr[..., 3:4].astype(np.float32) / 255.0


def circle_avatar(bgr, size):
    s = size * 4
    img = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (s, s), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, s - 1, s - 1), fill=255)
    img.putalpha(mask)
    return img.resize((size, size), Image.LANCZOS)


def rounded_mask(w, h, r):
    m = Image.new("L", (w * 3, h * 3), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 3 - 1, h * 3 - 1), r * 3, fill=255)
    return np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32)[..., None] / 255.0


class Encounter:
    def __init__(self, name, info, joke, now):
        self.name, self.info, self.joke = name, info, joke
        self.display = name
        self.born = self.last_seen = now
        self.died = None
        self.y = None
        self.card = None
        self.box = None  # latest live face box (x, y, w, h) in camera pixels


class Dashboard:
    def __init__(self, directory, jokebook, avatars, registered, audio=None):
        self.audio = audio
        self._drag = None
        self._ctl = None
        self.dir, self.jokes, self.avatars, self.registered = directory, jokebook, avatars, registered
        self.active, self.fading, self.pending = {}, [], {}
        self.presentation = False
        self._static, self._dyn, self._vmask = {}, {}, {}
        self._clock = None
        self._last = time.time()
        self.featured = None      # name shown on the big right-hand panel
        self._featured_since = 0.0

    # ------------------------------------------------------------ state
    def _update(self, names, now):
        for name in names:
            enc = self.active.get(name)
            if enc:
                enc.last_seen = now
                continue
            hits, last = self.pending.get(name, (0, now))
            hits = hits + 1 if now - last < 1.5 else 1
            self.pending[name] = (hits, now)
            if hits >= CONFIRM_HITS:  # confirmed: new encounter gets one fresh joke
                del self.pending[name]
                info = self.dir.get(name)
                joke = ""
                if info:
                    joke = self.jokes.next_joke(self.jokes.category_for(info["profession"], info["role"]))
                enc = self.active[name] = Encounter(name, info, joke, now)
                enc.display = self.dir.display_name(name)
                if self.audio:  # once per encounter; the audio side applies the cooldown and queue
                    self.audio.welcome(name, self.dir.spoken_name(name))
        for name, enc in list(self.active.items()):
            if now - enc.last_seen > GRACE:
                enc.died = now
                self.fading.append(self.active.pop(name))
        self.fading = [e for e in self.fading if now - e.died < FADE_OUT]
        for name in [n for n, (_, t) in self.pending.items() if now - t > 1.5]:
            del self.pending[name]

    # ------------------------------------------------------------ static parts
    def _static_layer(self):
        key = self.presentation
        if key in self._static:
            return self._static[key]
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((48, 40, 128, 88), 10, fill=RED)
        d.text((88, 64), "BNI", font=font("bold", 28), fill=(255, 255, 255), anchor="mm")
        d.text((150, 64), "Member Recognition", font=font("bold", 34), fill=TEXT, anchor="lm")
        d.text((PANEL_X, PANEL_Y - 4), "Present now", font=font("bold", 22), fill=MUTED)
        if not self.presentation:
            d.text((W // 2, H - 28), "F: full screen     M: mute     T: test audio     R: reload members.json     Q: quit",
                   font=font("sans", 15), fill=(90, 100, 122), anchor="mm")
        out = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        self._static[key] = out
        return out

    def _draw_clock(self, canvas):
        stamp = time.strftime("%H:%M")
        if self._clock is None or self._clock[0] != stamp:
            img = Image.new("RGBA", (400, 60), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.text((400, 30), time.strftime("%a, %d %b  ") + stamp, font=font("light", 28), fill=MUTED + (255,), anchor="rm")
            self._clock = (stamp, *to_patch(img))
        blend(canvas, self._clock[1], self._clock[2], W - 48 - 400, 34)

    # ------------------------------------------------------------ featured panel
    def _render_info(self, enc):
        """Info block that continues the portrait as one card: name, role / company, then the joke."""
        img = Image.new("RGBA", (PANEL_W, INFO_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        pad, tw = 6, PANEL_W - 12
        size = 42
        while size > 26 and d.textlength(enc.display, font=font("bold", size)) > tw:
            size -= 2
        head = [(enc.display, "bold", size, TEXT, size + 6)]
        if enc.info:
            if enc.info["role"]:
                head.append((enc.info["role"], "bold", 23, ACCENT, 32))
            if enc.info["company"]:
                head.append((enc.info["company"], "sans", 20, MUTED, 30))
            body, kind, indent = (f"{enc.joke}" if enc.joke else ""), "italic", 40
        else:
            head.append(("Welcome", "bold", 23, ACCENT, 32))
            body, kind, indent = "Welcome to the meeting. It is great to have you here today.", "sans", 0
        head_h = sum(h for *_, h in head)
        room = INFO_H - 2 * 26 - head_h - 30          # space left for the divider and the joke
        fs, lines = 30, []
        while fs >= 18:                                 # largest text that still fits fills the block
            lines = wrap(d, body, font(kind, fs), tw - indent)
            if len(lines) * int(fs * 1.38) <= room:
                break
            fs -= 1
        text_h = len(lines) * int(fs * 1.38)
        y = 8 + max(0, (room - text_h) // 4)           # centre the content, so no empty bottom
        for text, k, f, col, h in head:
            d.text((pad, y), fit(d, text, font(k, f), tw), font=font(k, f), fill=col + (255,))
            y += h
        y += 12
        d.line((pad, y, PANEL_W - pad, y), fill=(58, 70, 100, 255), width=1)
        y += 18
        if enc.info and body:
            d.text((pad - 2, y - 14), "\u201c", font=font("bold", 72), fill=ACCENT + (255,))
        for line in lines:
            d.text((pad + indent, y), line, font=font(kind, fs), fill=(226, 231, 242, 255))
            y += int(fs * 1.38)
        enc.card = to_patch(img)

    def _draw_featured(self, canvas, frame, now):
        enc = self.active.get(self.featured)
        opacity = 1.0
        if enc is None and self.fading:  # last person just left: dissolve their panel
            enc = max(self.fading, key=lambda e: e.died)
            opacity = 1 - ease((now - enc.died) / FADE_OUT)
        if enc is None or enc.box is None:
            if "idle" not in self._dyn:
                img = Image.new("RGBA", (PANEL_W, 160), (0, 0, 0, 0))
                ImageDraw.Draw(img).text((PANEL_W / 2, 80), "Waiting for members\u2026", font=font("light", 28),
                                         fill=MUTED + (255,), anchor="mm")
                self._dyn["idle"] = to_patch(img)
            blend(canvas, *self._dyn["idle"], PANEL_X, PANEL_Y + 200)
            return
        if enc.card is None:
            self._render_info(enc)
        if getattr(enc, "portrait", None) is None and enc.name in self.active:
            enc.portrait = self.live_crop(frame, enc.box, PANEL_W, PORTRAIT_H)  # still photo taken from the camera at recognition
        if getattr(enc, "portrait", None) is None:
            return
        fade_in = ease((now - max(enc.born, self._featured_since)) / FADE_IN) if enc.name in self.active else 1.0
        op = opacity * fade_in
        key = ("pmask", PANEL_W, PORTRAIT_H)
        if key not in self._dyn:
            self._dyn[key] = rounded_mask(PANEL_W, PORTRAIT_H, 18)
        blend(canvas, enc.portrait.astype(np.float32), self._dyn[key], PANEL_X, PANEL_Y + 40, op)
        blend(canvas, *enc.card, PANEL_X, PANEL_Y + 40 + PORTRAIT_H + 10, op)
        others = len(self.active) - 1
        if others > 0 and enc.name in self.active:
            k = ("more", others)
            if k not in self._dyn:
                img = Image.new("RGBA", (260, 30), (0, 0, 0, 0))
                ImageDraw.Draw(img).text((260, 0), f"+{others} more in view", font=font("sans", 18), fill=MUTED + (255,), anchor="ra")
                self._dyn[k] = to_patch(img)
            blend(canvas, *self._dyn[k], PANEL_X + PANEL_W - 260, PANEL_Y - 2)

    # ------------------------------------------------------------ video
    def _draw_video(self, canvas, frame, detections):
        vx, vy, vw, vh = VIDEO
        fh, fw = frame.shape[:2]
        s = min(vw / fw, vh / fh)
        nw, nh = int(fw * s), int(fh * s)
        small = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        labels = []
        for (x, y, w, h), name in detections:
            known = name != "Unknown"
            col = (130, 205, 74) if known else (80, 80, 230)
            x, y, w, h = int(x * s), int(y * s), int(w * s), int(h * s)
            cv2.rectangle(small, (x, y), (x + w, y + h), col, 3, cv2.LINE_AA)
            labels.append((x, y, self.dir.display_name(name) if known else name, known))
        if labels:
            pil = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil)
            f = font("bold", 24)
            for x, y, name, known in labels:
                tw = d.textlength(name, font=f)
                top = y - 38 if y - 38 > 0 else y + 4
                d.rectangle((x - 1, top, x + tw + 20, top + 36), fill=GREEN if known else (230, 80, 80))
                d.text((x + 10, top + 18), name, font=f, fill=(10, 14, 20), anchor="lm")
            small = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        if (nw, nh) not in self._vmask:
            self._vmask[(nw, nh)] = rounded_mask(nw, nh, 14)
        blend(canvas, small.astype(np.float32), self._vmask[(nw, nh)], vx + (vw - nw) // 2, vy + (vh - nh) // 2)

    # ------------------------------------------------------------ audio controls
    def _draw_controls(self, canvas):
        a = self.audio
        key = (a.muted, round(a.voice_volume, 2), round(a.background_volume, 2), a.status, a.available) if a else None
        if self._ctl is None or self._ctl[0] != key:
            px, py, pw, ph = PANEL
            img = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            d.rounded_rectangle((0, 0, pw - 1, ph - 1), 18, fill=CARD + (255,))
            on = bool(a and a.available)
            fg = TEXT if on else (95, 104, 125)
            for (bx, by, bw, bh), label, fill in (
                    (BTN_MUTE, "Unmute" if a and a.muted else "Mute", (150, 45, 55) if a and a.muted else (52, 62, 88)),
                    (BTN_TEST, "Test audio", (52, 62, 88))):
                d.rounded_rectangle((bx - px, by - py, bx - px + bw, by - py + bh), 10, fill=fill + (255,))
                d.text((bx - px + bw / 2, by - py + bh / 2), label, font=font("bold", 20), fill=fg + (255,), anchor="mm")
            for name, (sx, sy, sw) in SLIDERS.items():
                val = (a.voice_volume if name == "voice" else a.background_volume) if a else 0
                d.text((sx - px, sy - py - 38), f"{'Voice' if name == 'voice' else 'Applause'}   {int(round(val * 100))}%",
                       font=font("sans", 19), fill=(fg if on else (95, 104, 125)) + (255,))
                d.rounded_rectangle((sx - px, sy - py - 3, sx - px + sw, sy - py + 3), 3, fill=(62, 72, 98, 255))
                if val > 0:
                    d.rounded_rectangle((sx - px, sy - py - 3, sx - px + int(sw * val), sy - py + 3), 3,
                                        fill=(ACCENT if on else (95, 104, 125)) + (255,))
                kx = sx - px + int(sw * val)
                d.ellipse((kx - 11, sy - py - 11, kx + 11, sy - py + 11), fill=(fg if on else (95, 104, 125)) + (255,))
            status = a.status if a else "Audio disabled"
            d.text((BTN_MUTE[0] - px, 950 - py), fit(d, status, font("sans", 17), 700), font=font("sans", 17), fill=MUTED + (255,))
            self._ctl = (key, *to_patch(img))
        blend(canvas, self._ctl[1], self._ctl[2], PANEL[0], PANEL[1])

    def handle_mouse(self, event, x, y):
        """Mouse input in canvas coordinates: 1 = press, 0 = move, 4 = release."""
        a = self.audio
        if not a:
            return

        def inside(r, pad=0):
            return r[0] - pad <= x <= r[0] + r[2] + pad and r[1] - pad <= y <= r[1] + r[3] + pad

        if event == 1:
            if inside(BTN_MUTE):
                a.set_muted(not a.muted)
            elif inside(BTN_TEST):
                self.test_audio()
            else:
                for name, (sx, sy, sw) in SLIDERS.items():
                    if sx - 14 <= x <= sx + sw + 14 and abs(y - sy) <= 20:
                        self._drag = name
                        self._slide(x)
        elif event == 0 and self._drag:
            self._slide(x)
        elif event == 4 and self._drag:
            self._drag = None
            a.save()

    def test_audio(self):
        """Preview the welcome using a real member's first name (prefers members with details)."""
        if not self.audio:
            return
        names = list(self.avatars)
        known = [n for n in names if self.dir.display_name(n) != n or self.dir.get(n)]
        pick = (known or names or ["Guest"])[0]
        self.audio.test(self.dir.spoken_name(pick))

    def _slide(self, x):
        sx, _, sw = SLIDERS[self._drag]
        v = min(max((x - sx) / sw, 0.0), 1.0)
        (self.audio.set_voice_volume if self._drag == "voice" else self.audio.set_background_volume)(v)

    # ------------------------------------------------------------ featured person
    def _pick_featured(self, now):
        """One person fills the right side: the newest arrival, shown once the previous welcome audio is done."""
        live = {n: e for n, e in self.active.items() if e.box is not None and now - e.last_seen < 1.0}
        if not live:
            if self.featured not in self.active:
                self.featured = None
            return self.featured
        newest = max(live, key=lambda n: live[n].born)
        if self.featured not in live:
            self.featured, self._featured_since = newest, now
        elif newest != self.featured and live[newest].born > self._featured_since:
            # a new person arrived: show them right after the current welcome audio has finished
            busy = self.audio.busy if self.audio and self.audio.available else now - self._featured_since < 3.0
            if not busy:
                self.featured, self._featured_since = newest, now
        return self.featured

    @staticmethod
    def live_crop(frame, box, out_w, out_h):
        """Crop of the camera frame around a face, shaped out_w x out_h and kept fully inside the frame."""
        x, y, w, h = box
        fh, fw = frame.shape[:2]
        cw = min(max(w * 3.2, 1), fw, fh * out_w / out_h)
        ch = cw * out_h / out_w
        cx, cy = x + w / 2, y + h / 2 + h * 0.5
        x0 = int(min(max(cx - cw / 2, 0), fw - cw))
        y0 = int(min(max(cy - ch / 2, 0), fh - ch))
        return cv2.resize(frame[y0:y0 + int(ch), x0:x0 + int(cw)], (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    # ------------------------------------------------------------ public
    def render(self, frame, detections):
        """detections: list of ((x, y, w, h), name). Returns the BGR dashboard canvas."""
        now = time.time()
        dt, self._last = min(now - self._last, 0.25), now
        self._update({n for _, n in detections if n != "Unknown"}, now)
        for box, n in detections:
            if n in self.active:
                self.active[n].box = box
        self._pick_featured(now)
        canvas = self._static_layer().copy()
        self._draw_clock(canvas)
        self._draw_video(canvas, frame, detections)
        self._draw_featured(canvas, frame, now)
        self._draw_controls(canvas)
        return canvas
