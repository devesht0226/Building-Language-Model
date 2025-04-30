# tests/test_decoding.py
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lm_system.decoding.decoding_pipeline import DecodingPipeline

@pytest.fixture
def model_and_tokenizer():
    """Fixture to provide a model and tokenizer for testing"""
    model_name = "gpt2"  # Using the smallest GPT-2 model for testing
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Make sure tokenizer has a padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    return model, tokenizer

def test_decoding_pipeline_initialization(model_and_tokenizer):
    """Test that the decoding pipeline can be initialized"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    assert pipeline is not None

def test_greedy_decoding(model_and_tokenizer):
    """Test greedy decoding"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    pipeline.set_decoder("greedy")
    outputs = pipeline.generate_from_text("Hello, world!")
    
    print("Greedy decoding output:", outputs[0])
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)
    assert len(outputs[0]) > len("Hello, world!")

def test_temperature_sampling(model_and_tokenizer):
    """Test sampling with temperature"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    pipeline.set_decoder("sampling", {"temperature": 0.7})
    outputs = pipeline.generate_from_text("Hello, world!")
    
    print("Temperature sampling output:", outputs[0])
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)

def test_top_k_sampling(model_and_tokenizer):
    """Test top-k sampling"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    pipeline.set_decoder("top_k", {"k": 50, "temperature": 0.8})
    outputs = pipeline.generate_from_text("Hello, world!")
    
    print("Top-K sampling output:", outputs[0])
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)

def test_top_p_sampling(model_and_tokenizer):
    """Test top-p (nucleus) sampling"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    pipeline.set_decoder("top_p", {"p": 0.9, "temperature": 0.8})
    outputs = pipeline.generate_from_text("Hello, world!")
    
    print("Top-P sampling output:", outputs[0])
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)

def test_multiple_outputs(model_and_tokenizer):
    """Test generating multiple outputs"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    pipeline.set_decoder("top_p", {"p": 0.9, "temperature": 0.8})
    outputs = pipeline.generate_from_text("Hello, world!", num_outputs=3)
    
    print("Multiple outputs:")
    for i, output in enumerate(outputs):
        print(f"Output {i+1}: {output}")
    
    assert len(outputs) == 3
    assert all(isinstance(output, str) for output in outputs)

def test_next_token_from_logits(model_and_tokenizer):
    """Test the next_token_from_logits method"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    # Generate some logits
    inputs = tokenizer("Hello, world!", return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    
    # Test with different strategies
    strategies = ["greedy", "sampling", "top_k", "top_p"]
    for strategy in strategies:
        pipeline.set_decoder(strategy, {"temperature": 0.8, "k": 50, "p": 0.9})
        next_tokens = pipeline.next_token_from_logits(logits)
        
        print(f"{strategy} next token:", tokenizer.decode(next_tokens[0]))
        assert isinstance(next_tokens, list)
        assert len(next_tokens) == 1
        assert isinstance(next_tokens[0], int)

def test_custom_generation_loop(model_and_tokenizer):
    """Test the custom generation loop"""
    model, tokenizer = model_and_tokenizer
    pipeline = DecodingPipeline(model, tokenizer)
    
    # Initialize with prompt
    inputs = tokenizer("Once upon a time", return_tensors="pt")
    
    # Define a simple stopping criteria (stop on period)
    def stop_on_period(token_ids):
        # Check if period token is in the sequence
        period_id = tokenizer.convert_tokens_to_ids(".")
        return period_id in token_ids
    
    # Test with greedy decoding
    pipeline.set_decoder("greedy")
    outputs = pipeline.custom_generation_loop(
        inputs["input_ids"], 
        max_new_tokens=20,
        stopping_criteria=stop_on_period
    )
    
    print("Custom generation output:", outputs[0])
    assert len(outputs) == 1
    assert isinstance(outputs[0], str)
    assert outputs[0].startswith("Once upon a time")