"""Chooses five outfits for a customer. Needs outapes_model.pt only."""
import json
import re
import threading
from pathlib import Path

import numpy as np
import torch

import network

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
EXTRA = json.loads((Path(__file__).parent / "options.json").read_text(encoding="utf-8"))
ROLES = ("topwear", "bottomwear", "full_outfit", "layer", "outerwear")


def hex_to_lab(h):
    if not isinstance(h, str) or not HEX.match(h):
        raise ValueError(f"Invalid colour code: {h!r}. Use a form like #8C6342")
    r, g, b = ((v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4)
               for v in (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    xyz = ((r * .4124 + g * .3576 + b * .1805) / .95047, r * .2126 + g * .7152 + b * .0722,
           (r * .0193 + g * .1192 + b * .9505) / 1.08883)
    d = 6 / 29
    x, y, z = (t ** (1 / 3) if t > d ** 3 else t / (3 * d * d) + 4 / 29 for t in xyz)
    return 116 * y - 16, 500 * (x - y), 200 * (y - z)


def lab_to_hex(n):
    L, a, b = n[0] * 100, n[1] * 128, n[2] * 128
    y, d = (L + 16) / 116, 6 / 29
    x, y, z = (t ** 3 if t > d else 3 * d * d * (t - 4 / 29) for t in (y + a / 500, y, y - b / 200))
    x, z = x * .95047, z * 1.08883
    rgb = (3.2406 * x - 1.5372 * y - .4986 * z, -.9689 * x + 1.8758 * y + .0415 * z, .0557 * x - .2040 * y + 1.0570 * z)
    return "#" + "".join(f"{round(255 * min(1, max(0, 12.92 * c if c <= .0031308 else 1.055 * max(c, 0) ** (1 / 2.4) - .055))):02X}" for c in rgb)


class Recommender:
    def __init__(self, path, variety=2.0):
        """variety: how strongly to avoid repeating a main colour among the five outfits. 0 turns it off."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"Model file not found: {path}. Copy outapes_model.pt into this folder.")
        b = torch.load(path, map_location="cpu", weights_only=True)
        if b.get("kind") != "outapes_bundle_v1":
            raise ValueError(f"{path} was not made by 'outapes_model.py export'")
        self.meta, self.variety, self.lock = b["meta"], float(variety), threading.Lock()
        self.net = network.FashionSetTransformer(self.meta, network.ModelConfig(**b["config"]), network.build_attr_spec(self.meta))
        self.net.load_state_dict(b["state"], strict=True)
        self.net.eval()
        self.fields, self.roles = self.meta["outfit_categorical_names"], self.meta["roles"]
        self.names = {f: {i: v for v, i in d.items()} for f, d in self.meta["outfit_vocabs"].items()}
        self.color, self.cls = self.fields.index("color_name"), self.fields.index("class_name")
        self.choices = {n: {v.lower(): v for v in self.meta["profile_vocabs"][n] if v != "<UNK>"}
                        for n in self.meta["profile_categorical_names"]}
        self.groups = b["groups"]
        for g in self.groups.values():
            g["bag"] = self.net.match.bag(g["cat"].long(), g["present"]).to(torch.bool)
        self.classes = {self.names["class_name"][i] for g in self.groups.values()
                        for i in g["cat"][..., self.cls][g["present"]].unique().tolist()}

    def options(self):
        out = {n: list(v.values()) for n, v in self.choices.items()}
        out["measurement_ranges"], out["default_colours"] = EXTRA["measurement_ranges"], EXTRA["default_colours"]
        return out

    def keep_classes(self, allowed):
        """Drop outfits that use a garment type with no products. Returns the types dropped."""
        dropped = sorted(self.classes - set(allowed))
        if not dropped:
            return []
        bad = torch.zeros(len(self.names["class_name"]), dtype=torch.bool)
        bad[[i for i, n in self.names["class_name"].items() if n in dropped]] = True
        new = {}
        for key, g in self.groups.items():
            ok = ~(bad[g["cat"][..., self.cls].long()] & g["present"]).any(1)
            if int(ok.sum()) < 5:
                who = [next(v for v, i in self.meta["profile_vocabs"][n].items() if i == k) for n, k in zip(("gender", "occasion"), key)]
                raise ValueError(f"Fewer than 5 outfits with products are left for {who[0]}, {who[1]}")
            new[key] = {k: v[ok] for k, v in g.items()}
        self.groups = new
        self.classes -= set(dropped)
        return dropped

    def _choice(self, name, value):
        got = self.choices[name].get(str(value).strip().lower())
        if got is None:
            raise ValueError(f"Unknown {name}: {value!r}. Use one of: {', '.join(self.choices[name].values())}")
        return got

    def _encode(self, p):
        b, a = p["body"], p["appearance"]
        raw = dict(gender=b["gender"], body_shape=b["body_shape"], shirt_size=b["shirt_size"], fit_preference=b["fit_preference"],
                   skin_tone_name=a["skin_tone"]["name"], undertone=a["undertone"], contrast_level=a["contrast_level"],
                   hair_color_name=a["hair_color"]["name"], eye_color_name=a["eye_color"]["name"], occasion=p["occasion"]["primary_occasion"])
        raw = {k: self._choice(k, v) for k, v in raw.items()}
        d = EXTRA["default_colours"]
        colours = {"skin": a["skin_tone"].get("hex") or d["skin"][raw["undertone"]][raw["skin_tone_name"]],
                   "hair": a["hair_color"].get("hex") or d["hair"][raw["hair_color_name"]],
                   "eye": a["eye_color"].get("hex") or d["eyes"][raw["eye_color_name"]]}
        values = {f"{part}_{c}": v for part, h in colours.items() for c, v in zip("Lab", hex_to_lab(h))}
        values.update({k: v for k, v in b.items() if k in EXTRA["measurement_ranges"]})
        values["bmi"] = round(b["weight_kg"] / (b["height_cm"] / 100) ** 2, 1)
        num = np.array([float(values[n]) for n in self.meta["profile_numeric_names"]])
        num = (num - np.array(self.meta["profile_numeric_mean"])) / np.array(self.meta["profile_numeric_std"])
        cat = [self.meta["profile_vocabs"][n][raw[n]] for n in self.meta["profile_categorical_names"]]
        v = self.meta["profile_vocabs"]
        return (torch.tensor(num[None], dtype=torch.float32), torch.tensor([cat]),
                (v["gender"][raw["gender"]], v["occasion"][raw["occasion"]]), raw)

    def recommend(self, profile):
        num, cat, key, raw = self._encode(profile)
        g, body = self.groups[key], profile["body"]
        with torch.inference_mode(), self.lock:
            q, _, w = self.net.predict(num, cat)
            S = self.net.score(q, w, g["emb"].float(), g["bag"])[0].numpy()
        seen = [m for m, r in enumerate(self.roles) if r != "bottomwear"]  # every piece except trousers and jeans
        there = g["present"][:, seen].numpy()
        colours, types = g["cat"][:, seen, self.color].numpy(), g["cat"][:, seen, self.cls].numpy()
        used_c, used_t = np.zeros(len(self.names["color_name"])), np.zeros(len(self.names["class_name"]))
        left, picks = set(range(5)), []
        while left:
            adj = S - self.variety * (used_c[colours] * there).max(1) - 1.0 * (used_t[types] * there).max(1)
            adj[:, [x for x, _ in picks]] = -np.inf
            k, x = max(((k, int(adj[k].argmax())) for k in left), key=lambda t: adj[t])
            picks.append((x, float(S[k, x])))
            used_c[np.unique(colours[x][there[x]])] += 1
            used_t[np.unique(types[x][there[x]])] += 1
            left.remove(k)
        out = []
        for rank, (x, s) in enumerate(sorted(picks, key=lambda t: -t[1]), 1):
            o = {"rank": rank, "score": round(s, 3)}
            for m, role in enumerate(self.roles):
                o[role] = None
                if g["present"][x, m]:
                    v = {f: self.names[f][int(g["cat"][x, m, j])] for j, f in enumerate(self.fields)}
                    colour = v.pop("color_name")
                    v = {k: t for k, t in v.items() if t not in ("None", "<UNK>")}
                    v["size"] = str(body["pant_waist_inches"]) if role == "bottomwear" else raw["shirt_size"]
                    v["color"] = {"name": colour, "hex": lab_to_hex(g["lab"][x, m].float().tolist())}
                    o[role] = v
            out.append(o)
        return out
