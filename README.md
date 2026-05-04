# Face Parse & Skin Analysis Microservice

This repository contains a high-performance face parsing and skin analysis microservice built with FastAPI and PyTorch. It provides a RESTful API to process facial images, extract precise skin regions (excluding facial hair), and segment out just the head (eyes, lips, etc.) by precisely removing the background, neck, and hair.

## Features

- **Microservice Architecture**: Fully containerized using Docker, exposing a fast REST API via FastAPI.
- **Accurate Face Parsing**: Extracts facial features accurately using a pre-trained BiSeNet architecture.
- **Custom Beard/Facial Hair Masking**: Integrates a custom-trained U-Net model to separate facial hair from the skin, ensuring only pure skin is analyzed.
- **Precise Coordinate Extraction**: API endpoints return exact bounding coordinates (polygons) of the masked areas, allowing seamless frontend integration and drawing.

## Attribution

This project is built upon the incredible open-source community:

- **Face Parsing Model**: The core face parsing architecture and base weights (BiSeNet) are adapted from [yakhyo/face-parsing](https://github.com/yakhyo/face-parsing). We extend our sincere gratitude to the author for their excellent work.
- **Beard/Facial Hair Model**: The U-Net model used to segment and remove facial hair (`bluesense_sakal_unet_v3.pth`) was custom-trained with manual annotations specifically for this project to achieve higher precision on pure skin extraction.

## Getting Started

The easiest way to run the service is using Docker Compose. The default Dockerfile is configured to use the CPU version of PyTorch to ensure compatibility across all systems.

### Prerequisites
- Docker
- Docker Compose

### Running the Service

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd face_parse_project
   ```

2. Start the service:
   ```bash
   docker-compose up -d --build
   ```

3. The API will be available at `http://localhost:8000`. You can view the interactive documentation (Swagger UI) at `http://localhost:8000/docs`.

## API Endpoints

The microservice exposes the following endpoints under `/api/v1`. 

### 1. Extract Skin (`POST /api/v1/extract-skin`)
Upload an image. The service will run both BiSeNet and the custom U-Net to extract only the pure skin area, masking out the background, hair, eyes, and facial hair.

### 2. Extract Head (`POST /api/v1/extract-head`)
Upload an image. The service keeps the full facial structure (eyes, lips, eyebrows, skin, etc.) but strictly removes the background, hair, clothing, and neck. 

### 3. Extract Face Only (`POST /api/v1/extract-face`)
Upload an image. The service runs only the BiSeNet model for faster extraction. It extracts the general facial area without the secondary facial hair cleanup.

## API Response Format

All endpoints return a standardized JSON response containing Base64 encoded images and the exact pixel coordinates of the mask boundaries.

```json
{
    "success": true,
    "original_image": "iVBORw0KGgoAAAANSUhEUg...",  // Base64 string of original image
    "annotated_image": "iVBORw0KGgoAAAANSUhEUg...", // Base64 string of processed mask image
    "coordinates": [
        [
            [120, 150],
            [120, 151],
            [121, 152]
        ]
    ]
}
```
*Note: `coordinates` is a list of polygons, where each polygon is an array of `[x, y]` pixel coordinates perfectly tracing the boundaries of the mask.*

## Testing the Coordinates Visually

To make it incredibly easy to verify that the returned coordinates perfectly wrap the face, a `test_ui.html` file is included in the project.

1. Ensure the Docker container is running (`http://localhost:8000` or `http://localhost:8003` depending on your mapping).
2. Open the `test_ui.html` file directly in any modern web browser.
3. Upload an image and click "Test API".
4. The tool will hit the backend, receive the Base64 JSON, and use an HTML5 `<canvas>` to draw the `coordinates` array dynamically on top of the original image with a green outline. This is a great reference for how to implement the drawing logic in your own frontend!
