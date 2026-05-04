from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import logging
import base64

from app.core.masking import MaskingEngine

logger = logging.getLogger(__name__)

router = APIRouter()

# Initialize engines. 
# We use two instances: one that loads U-Net (slower init) and one that only uses BiSeNet.
engine_full = MaskingEngine(only_face=False)
engine_face_only = MaskingEngine(only_face=True)

def encode_image_to_base64(img):
    _, buffer = cv2.imencode('.png', img)
    return base64.b64encode(buffer).decode('utf-8')

async def process_image_upload(file: UploadFile, processor_func):
    """Helper function to read uploaded image and apply processor function"""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Process the image
        processed_img = processor_func(img_bgr)
        
        # Calculate coordinates of the non-black (masked) areas
        gray = cv2.cvtColor(processed_img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
        
        # Find contours with CHAIN_APPROX_SIMPLE (gives exact corners without redundant straight line points)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        coordinates = []
        for contour in contours:
            # Convert direct contour points to list of coordinates: [[x, y], [x, y], ...]
            pts = contour.reshape(-1, 2).tolist()
            if len(pts) > 2: # Only keep valid polygons
                coordinates.append(pts)
        
        return JSONResponse(content={
            "success": True,
            "original_image": encode_image_to_base64(img_bgr),
            "annotated_image": encode_image_to_base64(processed_img),
            "coordinates": coordinates
        })
        
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during image processing")

@router.post("/extract-skin", summary="Extract only pure skin", description="Applies BiSeNet for face parsing and U-Net for beard removal.")
async def extract_skin(file: UploadFile = File(...)):
    return await process_image_upload(file, engine_full.process_unet_cleaned)

@router.post("/extract-head", summary="Extract full head", description="Keeps the full face (eyes, lips, etc.) but removes background and hair.")
async def extract_head(file: UploadFile = File(...)):
    return await process_image_upload(file, engine_face_only.process_head_only)

@router.post("/extract-face", summary="Extract face only", description="Applies only BiSeNet to extract the face mask. Fast operation.")
async def extract_face(file: UploadFile = File(...)):
    return await process_image_upload(file, engine_face_only.process_face_only)
