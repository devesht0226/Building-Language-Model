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
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
from lm_system.decoding import Decoder
import lm_system.settings as cfg
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

app = FastAPI(title="Language Model System API", 
              description="API for text generation using various language models")


app.add_middleware(
    CORSMiddleware,
    allow_origins=cfg.origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class GenerationRequest(BaseModel):
    """Configuration model for text generation parameters."""
    trained_model_name: str = ""
    prompt: str = ""


@app.post("/generate")
async def generate(generate: GenerationRequest, generation_config: GenerationConfig
    # trained_model_name: str = Query(..., description="Name of the pre-trained model to use"),
    # prompt: str = Query(..., description="Text prompt to continue from"),
    # tokenizer_name: Optional[str] = Query(None, description="Optional tokenizer to use (defaults to model's tokenizer)"),
    # max_length: int = Query(20, description="Maximum number of tokens to generate"),
    # temperature: float = Query(1.0, description="Sampling temperature (lower = more deterministic)"),
    # top_k: Optional[int] = Query(None, description="Top-k sampling parameter"),
    # top_p: Optional[float] = Query(None, description="Top-p (nucleus) sampling parameter"),
    # sampling: str = Query("greedy", description="Sampling method (greedy, top_k, top_p, beam)"),
    # num_beams: Optional[int] = Query(None, description="Number of beams for beam search"),
    # repetition_penalty: float = Query(1.0, description="Penalty for repeating tokens (1.0 = no penalty)"),
    # no_repeat_ngram_size: int = Query(0, description="Size of n-grams that should not repeat"),
    # early_stopping: bool = Query(False, description="Whether to stop beam search early")
):
    """Generate text based on the provided configuration and prompt.
    
    This endpoint loads a pre-trained language model and generates text continuation
    for the given prompt using various sampling strategies and parameters.
    
    :return: Dictionary containing generated text, model used, and tokenizer used
    :rtype: Dict[str, str]
    :raises HTTPException: If model config not found (400) or generation fails (500)
    """
    trained_model_name = generate.trained_model_name
    prompt = generate.prompt
    try:
        logger.debug(f"Generating with '{trained_model_name}'")
        
        
        pipeline = TextGenerationPipeline(
            trained_model_name, 
            enable_timing=False,     # Change to False to disable timing
            save_timing_to_file=False  # Change to False to disable saving timing to file
        )
        
        # Generate text
        generated_text = pipeline(prompt, generation_config)
        
        
        return {
            "output": generated_text
        }

    except ValueError as e:
        raise HTTPException(status_code=404, detail=e)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=e)
    except Exception as e:
        logger.error(e)
        raise HTTPException(status_code=500, detail=e)


@app.post("/stream/generate")
async def stream_generate(generate: GenerationRequest, generation_config: GenerationConfig):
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
            logger.debug(f"Streaming generation with '{generate.trained_model_name}'")
            
            pipeline = TextGenerationPipeline(
                generate.trained_model_name, 
                enable_timing=False,
                save_timing_to_file=False
            )
            
            # Stream tokens as they are generated
            async for token in pipeline.generate_tokens(generate.prompt, generation_config):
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