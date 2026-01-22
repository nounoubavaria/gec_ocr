from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pathlib import Path
from pdf2image import convert_from_path
from ocr_engine import SimpleOCR
from llm_extractor import LLMExtractor, OCR_MODES, DEFAULT_MODE
import uvicorn
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="PDF OCR Engine",
    description="Extract text from PDF files using Tesseract OCR with per-page confidence scores"
)

# Initialize OCR engine with supported languages
ocr_engine = SimpleOCR(languages=['en', 'fr', 'ar'])

# Initialize DeepSeek-OCR extractor for vision-based OCR
llm_extractor = LLMExtractor(model="deepseek-ocr")

# Configuration
MAX_FILE_SIZE_MB = 50  # 50 MB max file size

@app.post("/extract")
async def extract_from_pdf(
    file: UploadFile = File(...),
    languages: str = Query("en,fr,ar", description="Comma-separated language codes (e.g., 'en,fr,ar')")
):
    """
    Extract text from all pages of a PDF file using Tesseract OCR

    Returns JSON with:
    - pages: Array of page objects with OCR text and confidence scores
    - total_pages: Total number of pages processed
    - processing_time_seconds: Time taken to process the PDF
    - extraction_date: ISO timestamp of when extraction occurred
    """

    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted"
        )

    # Read and validate file size
    contents = await file.read()
    file_size_mb = len(contents) / (1024 * 1024)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {MAX_FILE_SIZE_MB}MB, got {file_size_mb:.2f}MB)"
        )

    start_time = datetime.now()

    try:
        # Save temporary file
        temp_dir = Path("/tmp/ocr_processing")
        temp_dir.mkdir(exist_ok=True, parents=True)
        temp_path = temp_dir / file.filename

        with open(temp_path, 'wb') as f:
            f.write(contents)

        # Perform OCR on all pages
        ocr_result = ocr_engine.extract_all_pages(str(temp_path))

        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()

        # Build response
        response = {
            "success": True,
            "data": {
                "pages": ocr_result['pages'],
                "total_pages": ocr_result['total_pages']
            },
            "metadata": {
                "processing_time_seconds": round(processing_time, 2),
                "extraction_date": datetime.now().isoformat(),
                "file_name": file.filename,
                "file_size_mb": round(file_size_mb, 2)
            }
        }

        # Cleanup temporary file
        temp_path.unlink()

        return JSONResponse(
            content=response,
            status_code=200
        )

    except Exception as e:
        print(f"Error during extraction: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")

        raise HTTPException(
            status_code=500,
            detail=f"Error during OCR extraction: {str(e)}"
        )


@app.post("/extract-llm")
async def extract_with_deepseek_ocr(
    file: UploadFile = File(...),
    mode: str = Query(
        DEFAULT_MODE,
        description="OCR mode: ocr, text, markdown, layout, figure, grounding"
    )
):
    """
    Extract text from PDF using DeepSeek-OCR vision model.

    Modes:
    - ocr: Basic OCR (default) - extracts text freely
    - text: Text extraction mode
    - markdown: Converts document to markdown format
    - layout: Analyzes document layout structure
    - figure: Parses figures and charts
    - grounding: OCR with bounding box coordinates

    Note: Processing takes ~1-3 minutes per page on CPU.
    """

    # Validate file type
    if not file.filename.lower().endswith('.pdf'):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are accepted"
        )

    # Read and validate file size
    contents = await file.read()
    file_size_mb = len(contents) / (1024 * 1024)

    if file_size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {MAX_FILE_SIZE_MB}MB, got {file_size_mb:.2f}MB)"
        )

    start_time = datetime.now()

    try:
        # Save temporary file
        temp_dir = Path("/tmp/ocr_processing")
        temp_dir.mkdir(exist_ok=True, parents=True)
        temp_path = temp_dir / file.filename

        with open(temp_path, 'wb') as f:
            f.write(contents)

        # Convert PDF to images
        print("Converting PDF to images...")
        images = convert_from_path(str(temp_path), dpi=300)
        print(f"Converted {len(images)} pages")

        # Validate mode
        if mode not in OCR_MODES:
            mode = DEFAULT_MODE

        # Extract text from all pages using DeepSeek-OCR
        ocr_result = await llm_extractor.extract_all_pages(images, mode=mode)

        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()

        # Build response
        response = {
            "success": True,
            "data": {
                "pages": ocr_result['pages'],
                "total_pages": ocr_result['total_pages']
            },
            "metadata": {
                "processing_time_seconds": round(processing_time, 2),
                "extraction_date": datetime.now().isoformat(),
                "file_name": file.filename,
                "file_size_mb": round(file_size_mb, 2),
                "ocr_model": llm_extractor.model,
                "ocr_mode": ocr_result.get('mode', mode)
            }
        }

        # Cleanup temporary file
        temp_path.unlink()

        return JSONResponse(
            content=response,
            status_code=200
        )

    except Exception as e:
        print(f"Error during DeepSeek-OCR extraction: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")

        raise HTTPException(
            status_code=500,
            detail=f"Error during DeepSeek-OCR extraction: {str(e)}"
        )


@app.get("/")
async def root():
    return {
        "service": "PDF OCR Engine",
        "version": "7.0.0",
        "description": "Extract text from PDF pages using Tesseract OCR or DeepSeek-OCR",
        "endpoints": {
            "extract": {
                "path": "/extract",
                "method": "POST",
                "description": "Extract text from PDF using Tesseract OCR",
                "parameters": {
                    "file": "PDF file to process",
                    "languages": "Comma-separated language codes (default: en,fr,ar)"
                }
            },
            "extract-llm": {
                "path": "/extract-llm",
                "method": "POST",
                "description": "Extract text from PDF using DeepSeek-OCR vision model",
                "parameters": {
                    "file": "PDF file to process",
                    "mode": "OCR mode (default: ocr)"
                },
                "modes": {
                    "ocr": "Basic OCR - extracts text freely",
                    "text": "Text extraction mode",
                    "markdown": "Converts document to markdown format",
                    "layout": "Analyzes document layout structure",
                    "figure": "Parses figures and charts",
                    "grounding": "OCR with bounding box coordinates"
                },
                "example": "/extract-llm?mode=markdown"
            },
            "health": {
                "path": "/health",
                "method": "GET",
                "description": "Health check endpoint"
            },
            "llm-status": {
                "path": "/llm-status",
                "method": "GET",
                "description": "Check Ollama and DeepSeek-OCR model availability (includes available modes)"
            }
        }
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "ocr_engines": {
            "tesseract": {
                "endpoint": "/extract",
                "languages": ocr_engine.languages
            },
            "deepseek-ocr": {
                "endpoint": "/extract-llm",
                "model": llm_extractor.model,
                "available_modes": list(OCR_MODES.keys())
            }
        }
    }


@app.get("/llm-status")
async def llm_status():
    """Check if Ollama is running and the LLM model is available."""
    status = await llm_extractor.check_ollama_status()
    return status


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)