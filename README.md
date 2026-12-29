# OUTAPES API

Customer JSON in, five outfits with real products out. No `.npy` files and no GPU needed.

## Start

Put this folder in `mnemonicx`, then double-click **START.bat**. It copies the model, `.env` and photo map
from your other folders, installs the libraries, checks Qdrant, and opens the test screen.

## Start by hand (Windows PowerShell, inside this folder)

1. Copy into this folder:
   - `outapes_model.pt` from the training folder
   - `.env` and `product_images.json` from the old API folder
2. The old `.env` works as it is. The line `FASHION_CHECKPOINT` is not used.
   Photos are read from `../retrival/images`.
3. Install:

       python -m venv venv
       venv\Scripts\activate
       pip install -r requirements.txt

4. Check everything:

       python check_setup.py

   If it says Qdrant has no search index, run `python check_setup.py --create-index` once.

5. Start the API:

       python -m uvicorn api:app --port 8000

6. In a second window, open the test screen:

       venv\Scripts\activate
       python -m streamlit run streamlit_app.py

## Addresses

| Address | Use |
|---|---|
| `GET /health` | Shows whether products are connected |
| `GET /options` | Allowed values for your form |
| `POST /recommend` | Send a customer like `example_customer.json`, get five outfits |
| `/docs` | Try it in the browser |

BMI is calculated. The `hex` colours are optional. If they are missing, a typical colour for the chosen name is used.

`products` in the answer is `ok`, `not_configured` or `unavailable`. Outfits still come when products are off.

## Files

| File | Job |
|---|---|
| `START.bat`, `start.py` | Set up and start everything |
| `api.py` | The web addresses and input checks |
| `recommender.py`, `network.py` | Run the trained model |
| `products.py` | FashionCLIP and Qdrant search |
| `check_setup.py` | Tests your setup |
| `streamlit_app.py` | Test screen |
| `options.json` | Measurement ranges and default colours |

## Optional settings

Everything here has a default. Add a line to `.env` only to change it.

| Setting | Default |
|---|---|
| `IMAGES_DIR` | `../retrival/images` |
| `CLIP_MODEL_NAME` | `patrickjohncyh/fashion-clip` |
| `TOP_K` | `5` products for each garment |
| `COLOUR_VARIETY` | `2.0` |
| `API_KEY` | empty. Set it before going live, to require it in the `X-API-Key` header |
| `ALLOWED_ORIGINS` | `http://localhost:3000,http://localhost:8501` |
| `IMAGE_BASE_URL` | `/images` |
