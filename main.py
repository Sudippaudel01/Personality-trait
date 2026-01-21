"""
Main Application Entry Point
Enterprise-grade Personality Trait Detection API
"""

import logging
import os
import sys
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config.settings import get_settings
from src.api.routes import router
from src.api.middleware import setup_middleware
from src.api.dependencies import initialize_predictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ]
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Personality Trait Detection API...")
    settings = get_settings()
    
    # Initialize predictor with model
    logger.info("Initializing ML models...")
    initialize_predictor(model_type="ensemble")
    
    logger.info(f"API started successfully on {settings.API_HOST}:{settings.API_PORT}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Personality Trait Detection API...")


def create_application() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="""
# Personality Trait Detection API

Enterprise-grade API for detecting personality traits from website user behavior using KNN and SVM machine learning algorithms.

## Features

- **Big Five Personality Model**: Predicts Openness, Conscientiousness, Extraversion, Agreeableness, and Neuroticism
- **Multiple ML Models**: KNN, SVM, and Ensemble (combined) models
- **Real-time Predictions**: Fast inference for production use
- **Batch Processing**: Process multiple users in a single request
- **Detailed Analysis**: Get human-readable insights and recommendations

## Authentication

Protected endpoints require an API key in the `X-API-Key` header.

## Rate Limiting

Requests are rate-limited to prevent abuse. Default: 100 requests per minute.
        """,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    
    # Setup middleware
    setup_middleware(app)
    
    # Include API routes
    app.include_router(router, prefix=settings.API_PREFIX)
    
    # Root endpoint
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "name": settings.APP_NAME,
            "version": settings.APP_VERSION,
            "status": "running",
            "docs": "/docs",
            "api": settings.API_PREFIX,
        }
    
    return app


# Create the application instance
app = create_application()


if __name__ == "__main__":
    settings = get_settings()
    
    logger.info(f"Starting server on {settings.API_HOST}:{settings.API_PORT}")
    
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
        log_level=settings.LOG_LEVEL.lower(),
        access_log=True,
    )
