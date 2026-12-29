"""OUTAPES API.   Start it with:   python -m uvicorn api:app --port 8000"""
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from products import Products
from recommender import EXTRA, ROLES, Recommender

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
log = logging.getLogger("uvicorn.error")


def env(name, default=""):
    return os.getenv(name, "").strip() or default


def in_folder(p):
    return str((HERE / p).resolve()) if p else ""


IMAGES_DIR = in_folder(env("IMAGES_DIR", "../retrival/images"))
state = {"model": None, "products": None, "status": "not_configured"}


def connect_products(model):
    return Products(env("QDRANT_URL"), env("QDRANT_API_KEY"), env("QDRANT_COLLECTION"), env("CLIP_MODEL_NAME", "patrickjohncyh/fashion-clip"),
                    IMAGES_DIR, env("IMAGE_BASE_URL", "/images"), model.classes, int(env("TOP_K", "5")), in_folder("product_images.json"))


@asynccontextmanager
async def lifespan(app):
    model = state["model"] = Recommender(in_folder(env("MODEL_PATH", "outapes_model.pt")), float(env("COLOUR_VARIETY", "2.0")))
    log.info("Model loaded")
    if env("QDRANT_URL"):
        try:
            products = connect_products(model)
            dropped = model.keep_classes(products.available_classes())
            if dropped:
                log.info("Garment types left out because they have no products: %s", ", ".join(dropped))
            state.update(products=products, status="ok")
            log.info("Products connected")
        except Exception as e:  # outfits still work without products
            state["status"] = "unavailable"
            log.error("Products are OFF (%s). Run: python check_setup.py", type(e).__name__)
    else:
        log.warning("QDRANT_URL is empty in .env, so outfits come without products")
    yield


app = FastAPI(title="OUTAPES API", version="6.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-API-Key"],
                   allow_origins=[o.strip() for o in env("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:8501").split(",") if o.strip()])
if IMAGES_DIR and Path(IMAGES_DIR).is_dir():
    app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

R = EXTRA["measurement_ranges"]


def cm(name, room=0.15):  # a little outside the training data is allowed; clearly wrong values are not
    lo, hi = R[name]
    return Field(ge=round(lo * (1 - room)), le=round(hi * (1 + room)), allow_inf_nan=False)


class Body(BaseModel):
    gender: str
    height_cm: Annotated[float, cm("height_cm")]
    weight_kg: Annotated[float, cm("weight_kg")]
    body_shape: str
    neck_cm: Annotated[float, cm("neck_cm")]
    shoulder_width_cm: Annotated[float, cm("shoulder_width_cm")]
    chest_cm: Annotated[float, cm("chest_cm")]
    waist_cm: Annotated[float, cm("waist_cm")]
    hips_cm: Annotated[float, cm("hips_cm")]
    arm_length_cm: Annotated[float, cm("arm_length_cm")]
    inseam_cm: Annotated[float, cm("inseam_cm")]
    shirt_size: str
    pant_waist_inches: Annotated[int, cm("pant_waist_inches")]
    shoe_size_uk: Annotated[float, cm("shoe_size_uk")]
    fit_preference: str


class Colour(BaseModel):
    name: str
    hex: Optional[str] = None


class Appearance(BaseModel):
    skin_tone: Colour
    undertone: str
    contrast_level: str
    hair_color: Colour
    eye_color: Colour


class Occasion(BaseModel):
    primary_occasion: str


EXAMPLE = json.loads((HERE / "example_customer.json").read_text(encoding="utf-8"))


class Customer(BaseModel):
    model_config = {"json_schema_extra": {"example": EXAMPLE}}
    body: Body
    appearance: Appearance
    occasion: Occasion


@app.exception_handler(RequestValidationError)
async def bad_input(_, exc):  # says what is wrong without repeating the customer's details
    msg = [f"{'.'.join(str(x) for x in e['loc'] if x != 'body' or e['loc'].index(x))}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"detail": msg}, status_code=422)


def check_key(x_api_key: Annotated[Optional[str], Header()] = None):
    key = env("API_KEY")
    if key and not hmac.compare_digest((x_api_key or "").encode(), key.encode()):
        raise HTTPException(401, "Wrong or missing X-API-Key")


@app.get("/health")
def health():
    return {"status": "ok", "model": "v6", "products": state["status"]}


@app.get("/options", dependencies=[Depends(check_key)])
def options():
    return state["model"].options()


@app.post("/recommend", dependencies=[Depends(check_key)])
def recommend(customer: Customer):
    try:
        outfits = state["model"].recommend(customer.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e)) from None
    status = state["status"]
    if state["products"]:
        try:
            state["products"].add_matches(outfits, ROLES)
        except Exception as e:
            status = "unavailable"
            log.error("Product search failed: %s", type(e).__name__)
    if status != "ok":
        for o in outfits:
            for r in ROLES:
                if o[r]:
                    o[r]["catalog_matches"] = []
    return {"products": status, "recommendations": outfits}
