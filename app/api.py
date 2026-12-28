from typing import List
from fastapi import APIRouter, File, UploadFile, HTTPException, Request, Form
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from .data_utils import (
    MAX_ARCHIVE_BYTES,
    unpack_zip_and_split,
    save_single_image,
    refresh_train_val_split,
)
from .model_utils import train_model, predict, load_model, MODEL, LABELS

router = APIRouter()
templates = Jinja2Templates(directory="app/templates")
MAX_IMAGE_BYTES = 10 * 1024 * 1024


async def read_limited_image(image: UploadFile) -> bytes:
    """Read one uploaded image without buffering an unbounded request body."""
    image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image exceeds the 10 MB upload limit.")
    if not image_bytes:
        raise HTTPException(400, "Uploaded image is empty.")
    return image_bytes

@router.get("/")
def index():
    return {"msg": "Go to /web or use /train /add_image /predict endpoints"}

@router.get("/web", response_class=HTMLResponse)
def web_ui(request: Request):
    return templates.TemplateResponse(
    request=request,
    name="index.html",
    context={"request": request}
)
@router.post("/predict_form", response_class=HTMLResponse)
async def form_predict(request: Request, image: UploadFile = File(...)):
    try:
        img_bytes = await read_limited_image(image)
        label, conf = predict(img_bytes)

        result = {
            "prediction": label,
            "confidence": f"{conf*100:.2f}%"
        }

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"request": request, "result": result}
        )

    except HTTPException:
        raise
    except Exception as e:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "result": {
                    "prediction": "Error",
                    "confidence": str(e)
                }
            }
        )

@router.post("/add_image")
async def add_image(label: str = Form(...), images: List[UploadFile] = File(...)):
    saved = []
    for img in images:
        if not img.content_type or not img.content_type.startswith("image/"):
            raise HTTPException(400, f"{img.filename} is not an image.")
        try:
            saved.append(save_single_image(label, await read_limited_image(img)))
        except (OSError, ValueError) as error:
            raise HTTPException(400, str(error)) from error
    try:
        refresh_train_val_split()
    except ValueError as error:
        return {"status": "added", "label": label, "files": saved, "split_pending": str(error)}
    return {"status": "added", "label": label, "files": saved}

@router.post("/train")
async def train(dataset: UploadFile = File(None)):
    if dataset is not None:
        zip_bytes = await dataset.read(MAX_ARCHIVE_BYTES + 1)
        if len(zip_bytes) > MAX_ARCHIVE_BYTES:
            raise HTTPException(413, "Dataset archive exceeds the 100 MB upload limit.")
        try:
            unpack_zip_and_split(zip_bytes)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    else:
        try:
            refresh_train_val_split()
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    classes = train_model()
    global MODEL, LABELS
    MODEL, LABELS = load_model()
    return {"status": "trained", "classes": classes}

@router.post("/predict")
async def api_predict(image: UploadFile = File(...)):
    try:
        img_bytes = await read_limited_image(image)
        label, conf = predict(img_bytes)
        return {
            "filename": image.filename,
            "prediction": label,
            "confidence": f"{conf*100:.2f}%"
        }
    except ValueError as e:
        raise HTTPException(400, str(e))
