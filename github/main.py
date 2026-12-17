import io

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

app = FastAPI(title="AI Image Detector")

# TODO: after testing, replace "*" with your real frontend domain(s)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

IMG_SIZE = (224, 224)
MAX_BYTES = 5 * 1024 * 1024  # reject uploads over 5 MB

# Load once at startup (keeps memory low and requests fast)
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]
CHANNELS_FIRST = len(inp.shape) == 4 and inp.shape[1] == 3


@app.get("/")
def health():
    # Flutter can ping this on page load to wake the free server up
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="Image too large (max 5 MB)")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB").resize(IMG_SIZE)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Raw 0-255 pixels: preprocessing is already inside the model
    x = np.asarray(img, dtype=np.float32)[None, ...]  # (1, 224, 224, 3)
    if CHANNELS_FIRST:
        x = x.transpose(0, 3, 1, 2)

    p_real = float(sess.run(None, {inp.name: x})[0].reshape(-1)[0])

    # Class order follows folder names alphabetically: fake=0, real=1
    return {
        "label": "real" if p_real > 0.5 else "fake",
        "probability_real": round(p_real, 4),
        "note": "Probability estimate only. Not proof.",
    }
