"""FastAPI server for the lm_system package.

This module provides a REST API for interacting with language models.
The API allows for text generation with various parameters and models.

Main endpoints:
1. /generate - Generate text from a prompt with configurable parameters
2. /config - Get available models, tokenizers, and generation options
3. / - Root endpoint with API information

Usage example:
1. Run the server:
   $ uvicorn lm_system.main:app --reload
2. Open http://localhost:8000/docs in a browser to see the interactive API documentation
3. Make API calls:
   GET /generate?trained_model_name=ngram-2&prompt=Hello%20world&max_length=20
"""

from pathlib import Path
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel

from lm_system.pipeline import TextGenerationPipeline
from lm_system.models import Model
from lm_system.tokenizer import Tokenizer
import lm_system.settings as cfg
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

app = FastAPI(title="Language Model System API", 
             description="API for text generation using various language models")

class GenerationConfig(BaseModel):
    """Configuration model for text generation parameters."""
    max_length: int = 20
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    sampling: str = "greedy"
    num_beams: Optional[int] = None
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: int = 0
    early_stopping: bool = False
    prompt: str = ""
    tokenizer_name: Optional[str] = None

@app.get("/generate")
async def generate(
    trained_model_name: str = Query(..., description="Name of the pre-trained model to use"),
    prompt: str = Query(..., description="Text prompt to continue from"),
    tokenizer_name: Optional[str] = Query(None, description="Optional tokenizer to use (defaults to model's tokenizer)"),
    max_length: int = Query(20, description="Maximum number of tokens to generate"),
    temperature: float = Query(1.0, description="Sampling temperature (lower = more deterministic)"),
    top_k: Optional[int] = Query(None, description="Top-k sampling parameter"),
    top_p: Optional[float] = Query(None, description="Top-p (nucleus) sampling parameter"),
    sampling: str = Query("greedy", description="Sampling method (greedy, top_k, top_p, beam)"),
    num_beams: Optional[int] = Query(None, description="Number of beams for beam search"),
    repetition_penalty: float = Query(1.0, description="Penalty for repeating tokens (1.0 = no penalty)"),
    no_repeat_ngram_size: int = Query(0, description="Size of n-grams that should not repeat"),
    early_stopping: bool = Query(False, description="Whether to stop beam search early")
):
    """Generate text based on the provided configuration and prompt.
    
    This endpoint loads a pre-trained language model and generates text continuation
    for the given prompt using various sampling strategies and parameters.
    
    :return: Dictionary containing generated text, model used, and tokenizer used
    :rtype: Dict[str, str]
    :raises HTTPException: If model config not found (400) or generation fails (500)
    """
    try:
        logger.info(f"Generating text with model '{trained_model_name}' and tokenizer '{tokenizer_name or 'default'}'")
        
        # Load the model config YAML
        import yaml
        config_path = Path(cfg.MODEL_PATH) / "config" / f"{trained_model_name}.yaml"
        if not config_path.exists():
            error_msg = f"Model config not found: {config_path}"
            logger.error(error_msg)
            raise HTTPException(status_code=400, detail=error_msg)
        with open(config_path, "r") as f:
            model_config = yaml.safe_load(f)
        
        # Get tokenizer type and trained name
        tokenizer_type = model_config["tokenizer_type"]
        trained_tok_name = tokenizer_name or model_config.get("trained_tokenizer_name") or tokenizer_type
        
        # Load the tokenizer object
        try:
            tokenizer = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tok_name)
            logger.debug(f"Using tokenizer: {trained_tok_name}")
        except Exception as e:
            error_msg = f"Could not load tokenizer '{trained_tok_name}': {str(e)}"
            logger.error(error_msg)
            raise HTTPException(status_code=400, detail=error_msg)
        
        # Create the model with the tokenizer
        model = Model.from_pretrained(trained_model_name)
        
        # Override tokenizer if a specific one was requested
        if tokenizer_name and tokenizer_name != model.tokenizer.tokenizer_name:
            logger.info(f"Overriding model tokenizer with: {tokenizer_name}")
            model.tokenizer = tokenizer
        
        # Create generation config
        generation_config = {
            "max_length": max_length,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "sampling": sampling,
            "num_beams": num_beams,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "early_stopping": early_stopping
        }
        
        # Create pipeline (model contains its own tokenizer)
        pipeline = TextGenerationPipeline(model)
        
        # Generate text
        generated_text = pipeline(prompt, **generation_config)
        logger.info(f"Successfully generated text with model '{trained_model_name}'")
        
        return {
            "generated_text": generated_text,
            "model_used": trained_model_name,
            "tokenizer_used": trained_tok_name if trained_tok_name else "model default"
        }
    
    except ValueError as e:
        error_msg = f"Value error: {str(e)}"
        logger.error(error_msg)
        raise HTTPException(status_code=400, detail=error_msg)
    except Exception as e:
        error_msg = f"Generation failed: {str(e)}"
        logger.error(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)

@app.get("/config")
async def config():
    """Return available model configurations and generation options.
    
    This endpoint provides metadata about available models, tokenizers, and
    generation parameters that can be used with the /generate endpoint.
    
    :return: Dictionary containing available models, tokenizers, and generation options
    :rtype: Dict[str, Any]
    """
    # Get available models
    available_models = Model.available()
    
    # Get available tokenizers
    available_tokenizers = [
        {"name": tokenizer_cls.tokenizer_name, "description": tokenizer_cls.__doc__.split("\n")[0] if tokenizer_cls.__doc__ else ""}
        for tokenizer_cls in Tokenizer.__subclasses__()
    ]
    
    # Define available generation parameters
    generation_options = {
        "max_length": "int (1-100): Maximum number of tokens to generate",
        "temperature": "float (0.1-2.0): Controls randomness in sampling",
        "sampling": ["greedy", "top_k", "top_p", "beam"],
        "top_k": "int: Number of highest probability tokens to keep for top-k sampling",
        "top_p": "float (0-1): Cumulative probability threshold for nucleus sampling",
        "num_beams": "int: Number of beams for beam search decoding",
        "repetition_penalty": "float (1.0+): Penalty for repeating tokens",
        "no_repeat_ngram_size": "int: Size of n-grams that should not repeat",
        "early_stopping": "bool: Whether to stop beam search early"
    }
    
    logger.info("Serving configuration options for UI")
    return {
        "available_models": available_models,
        "available_tokenizers": available_tokenizers,
        "generation_options": generation_options
    }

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
        "version": "1.0",
        "description": "API for text generation using various language models",
        "endpoints": [
            {"path": "/", "method": "GET", "description": "This information"},
            {"path": "/generate", "method": "GET", "description": "Generate text from a prompt"},
            {"path": "/config", "method": "GET", "description": "Get available models and generation options"}
        ]
    }

