"""Finds real products for each recommended garment: FashionCLIP text -> Qdrant search inside the same garment type."""
import json
import re
from pathlib import Path
from urllib.parse import quote

IMAGE = re.compile(r"\.(jpe?g|png|webp|avif)(\?.*)?$", re.I)


def first_image(v):
    """The first photo path or link inside a text, list or dict."""
    if isinstance(v, str):
        return v if IMAGE.search(v) or re.match(r"https?://", v) else None
    if isinstance(v, dict):
        v = list(v.values())
    return next((x for x in map(first_image, v) if x), None) if isinstance(v, list) else None


def read_image_map(path):
    """product_images.json as {product id: photo}. Accepts {id: photo} or a list of products."""
    if not Path(path).is_file():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and len(data) < 5:  # the products may sit one level down, such as {"products": [...]}
        data = next((v for v in data.values() if isinstance(v, (dict, list)) and len(v) > 5), data)
    if isinstance(data, list):
        data = {next((str(d[k]) for k in ("product_id", "sku", "id") if d.get(k) is not None), ""): d for d in data if isinstance(d, dict)}
    found = {str(k).lower(): first_image(v) for k, v in data.items()}
    return {k: v for k, v in found.items() if k and v}


class Products:
    def __init__(self, url, api_key, collection, clip_model, images_dir, image_base_url, model_classes, top_k=5, image_map="product_images.json"):
        from qdrant_client import QdrantClient
        self.top_k, self.base, self.cache = top_k, (image_base_url or "/images").rstrip("/"), {}
        self.client = QdrantClient(url=url, api_key=api_key or None, timeout=15)
        self.collection = self._find_collection(collection)
        self._read_vector_setup()
        self._find_fields(model_classes)
        self.image_map = read_image_map(image_map)
        self.files = {}
        if images_dir and Path(images_dir).is_dir():
            for d in Path(images_dir).iterdir():
                if d.is_dir():
                    self.files[d.name] = {k: f.name for f in d.iterdir() if IMAGE.search(f.name) for k in (f.stem.lower(), f.name.lower())}
        self._load_clip(clip_model)

    # ---- one-time setup -------------------------------------------------
    def _find_collection(self, wanted):
        names = [c.name for c in self.client.get_collections().collections]
        if wanted in names:
            return wanted
        if not wanted and len(names) == 1:
            return names[0]
        raise ValueError(f"Set QDRANT_COLLECTION in .env to one of: {', '.join(names) or '(no collections found)'}")

    def _read_vector_setup(self):
        v = self.client.get_collection(self.collection).config.params.vectors
        self.vector_name = None
        if isinstance(v, dict):
            self.vector_name = next((n for n in v if "image" in n.lower()), next(iter(v), None))
            v = v[self.vector_name]
        self.size = v.size

    def _find_fields(self, model_classes):
        points = self.client.scroll(self.collection, limit=20, with_payload=True)[0]
        if not points:
            raise ValueError(f"Collection {self.collection} is empty")
        rows = [p.payload or {} for p in points]
        keys = sorted({k for r in rows for k in r})
        hits = {k: sum(isinstance(r.get(k), str) and r[k] in model_classes for r in rows) for k in keys}
        self.class_field = max(hits, key=hits.get) if hits else None
        if not self.class_field or not hits[self.class_field]:
            raise ValueError(f"No product field holds garment types such as 'topwear_men_t_shirt'. Fields found: {', '.join(keys)}")
        self.id_field = next((k for k in ("product_id", "sku", "id") if k in keys), None)
        pictures = [k for k in keys if any(isinstance(r.get(k), str) and IMAGE.search(r[k]) for r in rows)]
        self.image_field = next((k for k in ("image_url", "image_path", "path", "filename") if k in pictures), pictures[0] if pictures else None)

    def _load_clip(self, name):
        import torch
        from transformers import AutoTokenizer, CLIPTextModelWithProjection
        self.torch, self.tokenizer = torch, AutoTokenizer.from_pretrained(name)
        self.clip = CLIPTextModelWithProjection.from_pretrained(name).eval()
        if self.clip.config.projection_dim != self.size:
            raise ValueError(f"{name} makes vectors of {self.clip.config.projection_dim} numbers, but the collection uses {self.size}. "
                             "Set CLIP_MODEL_NAME to the model that was used to load the products.")

    def available_classes(self):
        """Garment types that have products. Needs the search index on the garment-type field."""
        r = self.client.facet(self.collection, key=self.class_field, limit=2000, exact=True)
        return {h.value: h.count for h in r.hits}

    # ---- used for every request ----------------------------------------
    def vectors(self, texts):
        if len(self.cache) > 20000:
            self.cache = {}
        cache = self.cache
        new = [t for t in dict.fromkeys(texts) if t not in cache]
        if new:
            with self.torch.inference_mode():
                e = self.clip(**self.tokenizer(new, padding=True, truncation=True, max_length=77, return_tensors="pt")).text_embeds
            cache.update(zip(new, (e / e.norm(dim=-1, keepdim=True)).tolist()))
        return [cache[t] for t in texts]

    def image_url(self, cls, ids, value):
        """ids: product id and Qdrant id. value: the photo stored in Qdrant, if any."""
        ids = [str(i).lower() for i in ids]
        options = [v for v in (value, *(self.image_map.get(i) for i in ids)) if isinstance(v, str) and v]
        link = next((v for v in options if re.match(r"https?://", v)), None)
        if link:
            return link
        folder = self.files.get(cls, {})
        names = [re.split(r"[\\/]", v)[-1] for v in options]
        found = next((folder[n] for n in [n.lower() for n in names] + ids if n in folder), None)
        if not found and not self.files and names and self.base != "/images":  # photos hosted elsewhere can't be checked here
            found = names[0]
        return f"{self.base}/{quote(cls)}/{quote(found)}" if found else None

    @staticmethod
    def describe(g):
        who = {"Men": " for men", "Women": " for women"}.get(g.get("gender"), "")
        pattern = "" if g.get("pattern", "Solid") == "Solid" else g["pattern"].lower() + " "
        return f"a photo of a {g['color']['name'].lower()} {pattern}{g['subcategory'].lower()}{who}"

    def add_matches(self, outfits, roles):
        """Adds catalog_matches to every garment. One network call for all garments."""
        from qdrant_client import models as m
        garments = [o[r] for o in outfits for r in roles if o[r]]
        requests = [m.QueryRequest(query=v, using=self.vector_name, limit=self.top_k + 5, with_payload=True,
                                   filter=m.Filter(must=[m.FieldCondition(key=self.class_field, match=m.MatchValue(value=g["class_name"]))]))
                    for g, v in zip(garments, self.vectors([self.describe(g) for g in garments]))]
        results = self.client.query_batch_points(self.collection, requests=requests)
        first_shown = set()
        for g, res in zip(garments, results):
            found = []
            for p in res.points:
                row = p.payload or {}
                pid = str(row.get(self.id_field) or p.id)
                found.append({"product_id": pid, "class_name": row.get(self.class_field), "similarity": round(p.score, 4)})
            # Two outfits may contain the same garment: start each with a different product where possible.
            lead = next((f for f in found if f["product_id"] not in first_shown), None)
            if lead:
                found.remove(lead)
                found.insert(0, lead)
                first_shown.add(lead["product_id"])
            g["catalog_matches"] = found[:self.top_k]
