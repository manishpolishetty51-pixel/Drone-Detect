"""Local member directory read from members.json (hot-reloads when edited)."""
import json
import re
from pathlib import Path

MEMBERS_FILE = Path(__file__).parent / "members.json"
FIELDS = ("full_name", "first_name", "company", "role", "profession")
TITLES = {"dr", "mr", "mrs", "ms", "miss", "prof", "sir", "ca", "adv", "er", "shri", "smt"}


def norm(name):
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


def first_word(text):
    """First real word of a name, skipping titles such as 'Dr.' or 'CA'."""
    words = str(text).split()
    for w in words:
        if w.strip(".").casefold() not in TITLES:
            return w.strip(",")
    return words[0] if words else ""


class MemberDirectory:
    """members.json is keyed by the photo's file name (without extension), e.g. 'Sri Ram':

        {"Sri Ram": {"full_name": "Sri Ram Kumar", "first_name": "Sriram",
                     "company": "...", "role": "...", "profession": "..."}}

    Every field is optional. full_name is what the dashboard shows; first_name is the only
    thing spoken aloud. Without first_name the first word of full_name is used, and without
    full_name the photo name is used. Members can be left out entirely."""

    def __init__(self, path=MEMBERS_FILE):
        self.path = Path(path)
        self.data = {}
        self._mtime = None
        self.reload(force=True)

    def reload(self, force=False):
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            if self._mtime is not None or force:
                self.data, self._mtime = {}, None
                if force:
                    print(f"No {self.path.name} found: members will get a neutral welcome.")
            return False
        if not force and mtime == self._mtime:
            return False
        self._mtime = mtime
        try:
            with open(self.path, encoding="utf-8-sig") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and isinstance(raw.get("members"), dict):
                raw = raw["members"]
            if not isinstance(raw, dict):
                raise ValueError("top level must be an object of name -> details")
        except (OSError, ValueError) as err:
            print(f"Could not read {self.path.name}: {err}")
            return True  # keep previous data, avoid crashing
        self.data = {
            norm(k): {f: str(v.get(f) or "").strip() for f in FIELDS}
            for k, v in raw.items() if isinstance(v, dict)
        }
        print(f"Loaded details for {len(self.data)} member(s) from {self.path.name}")
        return True

    def get(self, name):
        """Profile details (company / role / profession) or None when the member has none."""
        info = self.data.get(norm(name))
        if info and (info["company"] or info["role"] or info["profession"]):
            return info
        return None

    def display_name(self, name):
        """Complete name shown on the dashboard (photo name when no full_name is given)."""
        info = self.data.get(norm(name))
        return (info and info["full_name"]) or name

    def spoken_name(self, name):
        """First name announced through the speakers."""
        info = self.data.get(norm(name)) or {}
        return info.get("first_name") or first_word(info.get("full_name") or "") or first_word(name)
