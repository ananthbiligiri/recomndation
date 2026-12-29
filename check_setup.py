"""Checks your .env, model and Qdrant products. Prints no passwords or keys.

python check_setup.py                  only looks, changes nothing
python check_setup.py --create-index   also adds the search index on the garment-type field in Qdrant
"""
import sys

import api
from recommender import ROLES, Recommender


def main():
    model = Recommender(api.in_folder(api.env("MODEL_PATH", "outapes_model.pt")))
    print(f"OK   Model loaded, {len(model.classes)} garment types")
    if not api.env("QDRANT_URL"):
        sys.exit("STOP QDRANT_URL is empty in .env. The API still gives outfits, but without products.")
    print("...  Connecting to Qdrant and loading FashionCLIP (the first time downloads about 600 MB)")
    try:
        p = api.connect_products(model)
    except Exception as e:
        sys.exit(f"STOP {type(e).__name__}: {str(e)[:400]}")
    n = p.client.count(p.collection).count
    print(f"OK   Collection '{p.collection}' has {n:,} products")
    print(f"OK   Fields: garment type = {p.class_field}, product id = {p.id_field or '(Qdrant point id)'}, photo = {p.image_field or '(not in Qdrant)'}")
    print(f"OK   product_images.json: {len(p.image_map):,} photos. Photo folder: {sum(len(v) for v in p.files.values()) // 2:,} photos")

    if p.class_field not in (p.client.get_collection(p.collection).payload_schema or {}):
        if "--create-index" not in sys.argv:
            print(f"STOP Qdrant has no search index on '{p.class_field}'. Run: python check_setup.py --create-index")
            sys.exit(3)
        p.client.create_payload_index(p.collection, field_name=p.class_field, field_schema="keyword", wait=True)
        print(f"OK   Search index created on '{p.class_field}'")
    have = p.available_classes()
    missing = sorted(model.classes - set(have))
    print(f"OK   {len(model.classes) - len(missing)} garment types have products. Left out: {', '.join(missing) or 'none'}")
    model.keep_classes(have)

    # Search the whole shop with no filter. The right CLIP model finds the right garment type far more often than chance.
    names = sorted(c for c in model.classes if have[c] >= 20)[::3]
    right = 0
    for c, v in zip(names, p.vectors(["a photo of a " + c.split("_", 2)[-1].replace("_", " ") for c in names])):
        r = p.client.query_points(p.collection, query=v, using=p.vector_name, limit=10, with_payload=True).points
        right += sum(x.payload.get(p.class_field) == c for x in r) / 10
    score, chance = right / max(1, len(names)), sum(have[c] for c in names) / max(1, len(names)) / n
    print(f"{'OK  ' if score > max(.15, 4 * chance) else 'WARN'} FashionCLIP finds the right garment type {score:.0%} of the time (by luck: {chance:.0%})")
    if score <= max(.15, 4 * chance):
        print("     CLIP_MODEL_NAME is probably not the model that was used to load your products.")

    outfits = model.recommend(api.EXAMPLE)
    p.add_matches(outfits, ROLES)
    found = [m for o in outfits for r in ROLES if o[r] for m in o[r]["catalog_matches"]]
    print(f"{'OK  ' if found else 'WARN'} Example customer: {len(found)} products")
    print("\nFinished. Start the API with: python -m uvicorn api:app --port 8000")


if __name__ == "__main__":
    main()
