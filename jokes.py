"""Profession one-liners with a persistent no-repeat history (all local)."""
import hashlib
import json
import os
import random
import re
from pathlib import Path

HERE = Path(__file__).parent
BANK_FILE = HERE / "jokes_bank.json"
HISTORY_FILE = HERE / "joke_history.json"
RECENT_OPENERS = 6  # avoid reusing the same opening words this many jokes in a row


def _jid(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _opener(text):
    return " ".join(re.findall(r"[a-z']+", text.lower())[:2])


class JokeBook:
    def __init__(self, bank_path=BANK_FILE, history_path=HISTORY_FILE, rng=None):
        self.history_path = Path(history_path)
        self.rng = rng or random.Random()
        self.categories = {}
        try:
            with open(bank_path, encoding="utf-8") as f:
                raw = json.load(f).get("categories", {})
        except (OSError, ValueError) as err:
            print("Joke bank unavailable:", err)
            raw = {}
        for key, entry in raw.items():
            jokes = list(dict.fromkeys(j.strip() for j in entry.get("jokes", []) if j.strip()))
            kws = [k.lower() for k in entry.get("keywords", [])]
            self.categories[key] = {"keywords": kws, "jokes": jokes}
        self.history = self._load()

    # ---- persistence -------------------------------------------------
    def _load(self):
        try:
            with open(self.history_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("used"), dict):
                data.setdefault("openers", [])
                return data
        except (OSError, ValueError):
            pass
        return {"used": {}, "openers": []}

    def _save(self):
        tmp = self.history_path.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=1)
            os.replace(tmp, self.history_path)
        except OSError as err:
            print("Could not save joke history:", err)

    # ---- lookup ------------------------------------------------------
    def category_for(self, *texts):
        """Map profession/role text to a category key (falls back to 'general')."""
        text = " ".join(t for t in texts if t).lower().strip()
        if not text:
            return "general"
        norm = re.sub(r"[\s-]+", "_", text)
        if norm in self.categories:
            return norm
        best, best_len = "general", 0
        for key, entry in self.categories.items():
            for kw in entry["keywords"]:
                if re.search(r"\b" + re.escape(kw.strip()), text) and len(kw) > best_len:
                    best, best_len = key, len(kw)
        return best

    def pool_size(self, category):
        return len(self.categories.get(category, {}).get("jokes", []))

    def next_joke(self, category):
        entry = self.categories.get(category) or self.categories.get("general")
        if not entry or not entry["jokes"]:
            return ""
        category = category if category in self.categories else "general"
        jokes = entry["jokes"]
        used = set(self.history["used"].get(category, []))
        pool = [j for j in jokes if _jid(j) not in used]
        if not pool:  # collection exhausted: start a new cycle, skipping the last one shown
            last = self.history["used"].get(category, [])[-1:]
            self.history["used"][category] = []
            pool = [j for j in jokes if _jid(j) not in last] or jokes
        fresh = [j for j in pool if _opener(j) not in self.history["openers"]]
        choice = self.rng.choice(fresh or pool)
        self.history["used"].setdefault(category, []).append(_jid(choice))
        self.history["openers"] = (self.history["openers"] + [_opener(choice)])[-RECENT_OPENERS:]
        self._save()
        return choice
