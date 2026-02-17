"""FastAPI server for the lm_system package.

This module provides a REST API for interacting with language models.
The API allows for text generation with various parameters and models.

Main endpoints:
1. /generate - Generate text from a prompt with configurable parameters
2. /stream/generate - Stream text generation token-by-token using Server-Sent Events
3. /config - Get available models, tokenizers, and generation options
4. / - Root endpoint with API information

Usage example:
1. Run the server:
   $ uvicorn lm_system.main:app --reload
2. Open http://localhost:8000/docs in a browser to see the interactive API documentation
3. Make API calls:
   GET /generate?trained_model_name=ngram-2&prompt=Hello%20world&max_length=20
"""

from pathlib import Path
from typing import Dict, Any, Optional, List
import json

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from lm_system.generate import TextGenerationPipeline, GenerationConfig
from lm_system.models import Model
from lm_system.processing.tokenizer import Tokenizer
from lm_system.processing.dataset import Dataset
from lm_system.processing.decoding import Decoder
import lm_system.settings as cfg

# Use centralized logging
logger = cfg.MODULE_LOG

app = FastAPI(title="Language Model System API", 
              description="API for text generation using various language models")


app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    """Request model for text generation."""
    trained_model_name: str
    prompt: str

class GenerationConfigRequest(BaseModel):
    """Configuration model for text generation parameters."""
    max_length: int = 20
    min_length: int = 0
    strategy: str = "greedy"
    temperature: float = 1.0
    k: int = 50
    p: float = 0.9
    num_beams: int = 2

class GenerateRequestBody(BaseModel):
    """Complete request body for text generation."""
    generate: GenerateRequest
    generation_config: GenerationConfigRequest = GenerationConfigRequest()

class GenerationRequest(BaseModel):
    """Configuration model for text generation parameters."""
    trained_model_name: str = ""
    prompt: str = ""


@app.post("/generate", response_model=Dict[str, str])
async def generate(request: GenerateRequestBody):
    """Generate text based on the provided configuration and prompt.
    
    This endpoint loads a pre-trained language model and generates text continuation
    for the given prompt using various sampling strategies and parameters.
    
    :return: Dictionary containing generated text, model used, and tokenizer used
    :rtype: Dict[str, str]
    :raises HTTPException: If model config not found (400) or generation fails (500)
    """
    try:
        # Extract data from the structured request
        trained_model_name = request.generate.trained_model_name
        prompt = request.generate.prompt
        
        if not trained_model_name:
            raise ValueError("trained_model_name is required")
        if not prompt:
            raise ValueError("prompt is required")
            
        logger.debug(f"Generating with '{trained_model_name}'")
        
        # Create generation config from the structured request
        generation_config_data = {
            "max_length": request.generation_config.max_length,
            "min_length": request.generation_config.min_length,
            "strategy": request.generation_config.strategy,
            "temperature": request.generation_config.temperature,
            "k": request.generation_config.k,
            "p": request.generation_config.p,
            "num_beams": request.generation_config.num_beams
        }
        generation_config = GenerationConfig(**generation_config_data)
        
        pipeline = TextGenerationPipeline(trained_model_name)
        
        # Generate text
        generated_text = pipeline(prompt, generation_config)
           
        return {
            "output": generated_text
        }

    except ValueError as e:
        logger.error(f"Value error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except FileNotFoundError as e:
        logger.error(f"File not found: {str(e)}")
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Generation error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/stream/generate")
async def stream_generate(request: GenerateRequestBody):
    """Stream text generation token by token as they are generated.
    
    This endpoint provides real-time streaming of text generation using Server-Sent Events (SSE).
    Tokens are sent to the client as they are generated, providing immediate feedback.
    
    :param generate: Generation request containing model name and prompt
    :param generation_config: Configuration for text generation
    :return: Streaming response with tokens as Server-Sent Events
    :rtype: StreamingResponse
    """
    async def token_generator():
        try:
            logger.debug(f"Streaming generation with '{request.generate.trained_model_name}'")
            
            pipeline = TextGenerationPipeline(
                request.generate.trained_model_name
            )
            
            # Create generation config from the structured request
            generation_config_data = {
                "max_length": request.generation_config.max_length,
                "min_length": request.generation_config.min_length,
                "strategy": request.generation_config.strategy,
                "temperature": request.generation_config.temperature,
                "k": request.generation_config.k,
                "p": request.generation_config.p,
                "num_beams": request.generation_config.num_beams
            }
            generation_config = GenerationConfig(**generation_config_data)
            
            # Stream tokens as they are generated
            async for token in pipeline.generate_tokens(request.generate.prompt, generation_config):
                # Format as Server-Sent Event
                yield f"data: {json.dumps({'token': token})}\n\n"
                
            # Send completion signal
            yield f"data: {json.dumps({'done': True})}\n\n"
            
        except ValueError as e:
            logger.error(f"Value error in streaming generation: {str(e)}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        except FileNotFoundError as e:
            logger.error(f"File not found in streaming generation: {str(e)}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        except Exception as e:
            logger.error(f"Error in streaming generation: {str(e)}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
    
    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Content-Type": "text/event-stream"
        }
    )


@app.get("/config")
async def config():
    """Return available model configurations and generation options.
    
    This endpoint provides metadata about available models, tokenizers, and
    generation parameters that can be used with the /generate endpoint.
    

    :return: Dictionary containing available models, tokenizers, and generation options
    :rtype: Dict[str, Any]
    """    
    logger.info("GET configuration options for UI")
    options = {
        "models": Model.available(),
        "tokenizers": Tokenizer.available(),
        "datasets": Dataset.available(),
        "configurations": {
            "models": Model.configurations(),
            "tokenizers": Tokenizer.configurations(),
        },
        "generation_options": Decoder.available()
    } 
    print(options)
    return options


@app.get("/")
async def root():
    """Root endpoint with API information.
    
    This endpoint provides basic information about the API including
    available endpoints and their descriptions.
    
    :return: Dictionary containing API metadata and endpoint information
    :rtype: Dict[str, Any]
    """
    return {
        "name": "Language Model System API",
        "version": "0.0.1",
        "description": "API for text generation using various language models",
        "endpoints": [
            {"path": "/", "method": "GET", "description": "This information"},
            {"path": "/generate", "method": "POST", "description": "Generate text from a prompt"},
            {"path": "/stream/generate", "method": "POST", "description": "Stream text generation token-by-token using Server-Sent Events"},
            {"path": "/config", "method": "GET", "description": "Get available models and generation options"}
        ]
    }


@app.post("/test")
async def test_generate(request: Dict[str, Any]):
    """Test endpoint for debugging generation."""
    try:
        return {"message": "Test endpoint working", "received": request}
    except Exception as e:
        logger.error(f"Test error: {str(e)}")
        return {"error": str(e)}