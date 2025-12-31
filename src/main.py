from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from pathlib import Path
from ocr_engine import SimpleOCR
from llm_extractor import LLMExtractor
from pattern_extractor import PatternExtractor
import uvicorn
from datetime import datetime

# Initialize FastAPI app
app = FastAPI(
    title="PDF OCR Engine",
    description="Extract text from PDF files using Tesseract OCR with per-page confidence scores"
)

# Initialize OCR engine with supported languages
ocr_engine = SimpleOCR(languages=['en', 'fr', 'ar'])

# Initialize LLM extractor (using 3b for faster CPU inference)
llm_extractor = LLMExtractor(model="qwen2.5:3b")

# Initialize pattern-based extractor (fast, deterministic)
pattern_extractor = PatternExtractor()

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
                "file_size_mb": round(file_size_mb, 2),
                "languages_used": ocr_engine.languages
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
async def extract_structured_from_pdf(
    file: UploadFile = File(...),
    languages: str = Query("en,fr,ar", description="Comma-separated language codes (e.g., 'en,fr,ar')")
):
    """
    Extract structured data from PDF using OCR + LLM.

    1. Performs OCR on all pages
    2. Sends combined text to Qwen2.5 3B via Ollama
    3. Returns structured JSON with extracted fields

    Note: LLM processing takes ~15-30 seconds on CPU.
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

        # Step 1: Perform OCR on all pages
        ocr_result = ocr_engine.extract_all_pages(str(temp_path))
        ocr_time = (datetime.now() - start_time).total_seconds()

        # Combine all page texts for LLM
        combined_text = "\n\n--- Page {page_num} ---\n\n".join(
            f"--- Page {page['page_number']} ---\n{page['text']}"
            for page in ocr_result['pages']
        )

        # Step 2: Extract structured data via LLM
        llm_start = datetime.now()
        structured_data = await llm_extractor.extract_structured_data(combined_text)
        llm_time = (datetime.now() - llm_start).total_seconds()

        # Calculate total processing time
        total_time = (datetime.now() - start_time).total_seconds()

        # Build response
        response = {
            "success": True,
            "data": {
                "structured": structured_data,
                "ocr_pages": ocr_result['pages'],
                "total_pages": ocr_result['total_pages']
            },
            "metadata": {
                "processing_time_seconds": round(total_time, 2),
                "ocr_time_seconds": round(ocr_time, 2),
                "llm_time_seconds": round(llm_time, 2),
                "extraction_date": datetime.now().isoformat(),
                "file_name": file.filename,
                "file_size_mb": round(file_size_mb, 2),
                "languages_used": ocr_engine.languages,
                "llm_model": llm_extractor.model
            }
        }

        # Cleanup temporary file
        temp_path.unlink()

        return JSONResponse(
            content=response,
            status_code=200
        )

    except Exception as e:
        print(f"Error during LLM extraction: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")

        raise HTTPException(
            status_code=500,
            detail=f"Error during LLM extraction: {str(e)}"
        )


@app.post("/extract-pattern")
async def extract_structured_pattern(
    file: UploadFile = File(...),
    languages: str = Query("en,fr,ar", description="Comma-separated language codes (e.g., 'en,fr,ar')")
):
    """
    Extract structured data from PDF using OCR + Pattern matching (fast, deterministic).

    1. Performs OCR on all pages
    2. Uses regex patterns and heuristics to extract structured fields
    3. Returns structured JSON with extracted fields

    Advantages over /extract-llm:
    - Much faster (~1s vs 15-30s)
    - Deterministic and reliable for standardized administrative formats
    - No dependency on LLM service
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

        # Step 1: Perform OCR on all pages
        ocr_result = ocr_engine.extract_all_pages(str(temp_path))
        ocr_time = (datetime.now() - start_time).total_seconds()

        # Combine all page texts for pattern extraction
        combined_text = "\n\n".join(
            f"--- Page {page['page_number']} ---\n{page['text']}"
            for page in ocr_result['pages']
        )

        # Step 2: Extract structured data via pattern matching
        pattern_start = datetime.now()
        structured_data = pattern_extractor.extract_structured_data(combined_text)
        pattern_time = (datetime.now() - pattern_start).total_seconds()

        # Calculate total processing time
        total_time = (datetime.now() - start_time).total_seconds()

        # Build response
        response = {
            "success": True,
            "data": {
                "structured": structured_data,
                "ocr_pages": ocr_result['pages'],
                "total_pages": ocr_result['total_pages']
            },
            "metadata": {
                "processing_time_seconds": round(total_time, 2),
                "ocr_time_seconds": round(ocr_time, 2),
                "pattern_time_seconds": round(pattern_time, 3),
                "extraction_date": datetime.now().isoformat(),
                "file_name": file.filename,
                "file_size_mb": round(file_size_mb, 2),
                "languages_used": ocr_engine.languages,
                "extraction_method": "pattern_matching"
            }
        }

        # Cleanup temporary file
        temp_path.unlink()

        return JSONResponse(
            content=response,
            status_code=200
        )

    except Exception as e:
        print(f"Error during pattern extraction: {str(e)}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")

        raise HTTPException(
            status_code=500,
            detail=f"Error during pattern extraction: {str(e)}"
        )


@app.get("/")
async def root():
    return {
        "service": "PDF OCR Engine",
        "version": "5.0.0",
        "description": "Extract text from PDF pages with Tesseract OCR and structured extraction (LLM or Pattern-based)",
        "endpoints": {
            "extract": {
                "path": "/extract",
                "method": "POST",
                "description": "Extract raw text from PDF file using Tesseract OCR",
                "parameters": {
                    "file": "PDF file to process",
                    "languages": "Comma-separated language codes (default: en,fr,ar)"
                }
            },
            "extract-llm": {
                "path": "/extract-llm",
                "method": "POST",
                "description": "Extract structured data from PDF using OCR + LLM (Qwen2.5 3B)",
                "parameters": {
                    "file": "PDF file to process",
                    "languages": "Comma-separated language codes (default: en,fr,ar)"
                },
                "note": "Processing takes ~15-30 seconds on CPU. Recommended for production use."
            },
            "extract-pattern": {
                "path": "/extract-pattern",
                "method": "POST",
                "description": "Extract structured data from PDF using OCR + Pattern matching (experimental)",
                "parameters": {
                    "file": "PDF file to process",
                    "languages": "Comma-separated language codes (default: en,fr,ar)"
                },
                "note": "Very fast (~1s) but less accurate. Not recommended for production."
            },
            "health": {
                "path": "/health",
                "method": "GET",
                "description": "Health check endpoint"
            },
            "llm-status": {
                "path": "/llm-status",
                "method": "GET",
                "description": "Check Ollama and LLM model availability"
            }
        }
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "ocr_engine": "Tesseract",
        "supported_languages": ocr_engine.languages
    }


@app.get("/llm-status")
async def llm_status():
    """Check if Ollama is running and the LLM model is available."""
    status = await llm_extractor.check_ollama_status()
    return status


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)