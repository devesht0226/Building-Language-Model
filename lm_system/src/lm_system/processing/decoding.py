"""Decoding strategies for text generation in the lm_system package.

This module provides different decoding strategies to generate text from language models.
The strategies are organized into conceptual categories based on the lecture framework:

1. Sampling Methods: How to select tokens from probability distributions
2. Scoring Methods: How to modify probabilities before sampling  
3. Individual Strategies: Beam Search and Contrastive Search

Usage examples:
>>> from lm_system.decoding.decoding import Decoder
>>> decoder = Decoder.get("greedy")
>>> next_token_id = decoder(logits)
"""

import torch
import torch.nn.functional as F
from numpy import inf
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from lm_system.processing.tokenizer import BatchEncoding
from lm_system.models import Model
from lm_system.processing.tokenizer import Tokenizer
from dataclasses import dataclass
try:
    import fasttext
    import fasttext.util
    FASTTEXT_AVAILABLE = True
except ImportError:
    FASTTEXT_AVAILABLE = False
    fasttext = None
import lm_system.settings as cfg


logger = cfg.MODULE_LOG


class GenerationConfig(BaseModel):
    """Configuration model for text generation parameters.
    # TODO at some point, all viable I/O parameters should be managed via the pydantic models (instead of class variables)
    # TODO switch to using the sampling parameter from this class 
    # TODO use repetition penalty as scoring parameters
    :param max_length: Maximum number of new tokens to generate
    :param min_length: Minimum number of new tokens to generate before allowing EOS
    :param temperature: Controls randomness (1.0 = normal, <1.0 = more deterministic)
    :param k: Parameter for top-k sampling
    :param p: Parameter for nucleus sampling (top-p)
    :param sampling: Sampling strategy to use (Greedy, Ancestral, BeamSearch, AdaptiveGreedyContrastive?)
    :param num_beams: Number of beams for beam search
    :param repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
    :param no_repeat_ngram_size: Size of n-grams that should not repeat
    :param early_stopping: Whether to stop beam search early (for beam search only)
    :param alpha: Weight for the degeneration penalty in contrastive search (0-1)
    :param history_size: Number of previous tokens to consider for similarity in contrastive search
    :param repetition_window: How far back to look for repetition in adaptive strategy (default: 8)
    :param repetition_threshold: How many repeats trigger switch to contrastive in adaptive strategy (default: 2)
    :param contrastive_duration: Minimum tokens to stay in contrastive mode in adaptive strategy (default: 5)
    :param return_patience: Tokens without repetition before returning to greedy in adaptive strategy (default: 3)
    """
    max_length: int = 20
    min_length: int = 0
    temperature: float = 1.0
    k: int = 200
    p: float = 1
    strategy: str = "greedy"
    num_beams: int = 1
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: Optional[int] = 0
    alpha: float = 0.6 
    history_size: int = 20
    repetition_window: int = 8
    repetition_threshold: int = 2
    contrastive_duration: int = 5 
    return_patience: int = 3
    
    # N-gram smoothing parameters (optional, can be toggled on/off)
    smoothing_method: Optional[str] = None
    smoothing_alpha: float = 0.1  # Laplace smoothing parameter
    smoothing_lambda: float = 0.4  # Stupid backoff parameter
    smoothing_threshold: int = 5  # Good-Turing threshold


@dataclass
class DecodingHistory():
    encodings: BatchEncoding = None
    embeddings: torch.Tensor = None
    uses_embedding: bool = False
    tokenizer: Tokenizer = None
    vocabulary_emb: torch.Tensor = None
    ft = None  # A fasttext model

    def add_token_id(self, token_id: torch.Tensor) -> None:
        """ Pass a 2D tensor to add it to the `encodings` """
        if token_id.size()[0] == 1:  # rescale tensor if needed
            token_id = token_id.expand(1, -1)
        self.encodings['input_ids'] = torch.cat(
            (self.encodings['input_ids'], token_id), 1)
        if self.uses_embedding:
            emb = self.get_embedding(token_id=token_id)
            self.embeddings = torch.cat((self.embeddings, emb), 0)

    def init_embeddings(self, tokenizer: Tokenizer) -> None:
        """ get embeddings for the history and for the complete vocabulary """
        self.tokenizer = tokenizer
        self.uses_embedding = True
<<<<<<< HEAD
        if not FASTTEXT_AVAILABLE:
            logger.warning("fasttext not available, contrastive decoding will not work")
            self.ft = None
            self.embeddings = None
            self.vocabulary_emb = None
            return
=======
        
        if not FASTTEXT_AVAILABLE:
            logger.warning("FastText not available. Skipping embedding initialization.")
            return
            
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
        fasttext.util.download_model('en', if_exists='ignore')
        self.ft = fasttext.load_model(cfg.FASTTEXT_MODEL)
        
        self.embeddings = torch.cat([
            self.get_embedding(token=token)
            for token in tokenizer.decode(self.encodings["input_ids"][0])
            ], 0)

        # Embed vocabulary 
        if FASTTEXT_AVAILABLE and self.ft is not None:
            self.vocabulary_emb = torch.tensor(np.asarray(
                [self.ft.get_word_vector(_token)
                 for _token in tokenizer.vocab]))
        else:
            # Use zero embeddings if fasttext is not available
            vocab_size = len(tokenizer.vocab)
            self.vocabulary_emb = torch.zeros((vocab_size, 300))
    
    def get_embedding(self, token_id: torch.Tensor | None = None, token: str | None = None):
        if not FASTTEXT_AVAILABLE or self.ft is None:
<<<<<<< HEAD
            raise RuntimeError("fasttext not available for embeddings")
=======
            # Return a zero embedding if fasttext is not available
            return torch.zeros((1, 300))  # Default fasttext dimension
            
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
        if token:
            embedding = torch.reshape(
                torch.tensor(self.ft.get_word_vector(token)), (1, -1))
        elif token_id:
            _ = self.tokenizer.decode(token_id[0])[0]
            embedding = torch.reshape(
                torch.tensor(self.ft.get_word_vector(_)), (1, -1))
        return embedding
            

# BASE CLASSES
class Decoder(ABC):
    """Base class for all decoding strategies."""
    
    @classmethod
    def get(cls, method_name: str, **kwargs):
        """Get a decoding strategy by name.
        
        Args:
            method_name: Name of the decoding strategy to use
            **kwargs: Additional arguments for the decoding strategy
            
        Returns:
            An instance of the requested decoding strategy
            
        Raises:
            ValueError: If no decoding strategy with the given name exists
        """
        # Search through all decoder subclasses
        all_decoder_classes = []
        all_decoder_classes.extend(SamplingMethod.__subclasses__())
        all_decoder_classes.extend(ScoringMethod.__subclasses__())
        all_decoder_classes.extend(SmoothingMethod.__subclasses__())
        # Also search direct Decoder subclasses (like AdaptiveGreedyContrastive)
        all_decoder_classes.extend(cls.__subclasses__())

        for decoder_class in all_decoder_classes:
            if hasattr(decoder_class, 'name') and method_name == decoder_class.name:
                return decoder_class(**kwargs)
        raise ValueError(f"No registered decoding strategy with name '{method_name}'")
    
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available decoding strategies.
        
        Returns:
            List of dictionaries with strategy names and descriptions
        """
        return {
            "strategies": SamplingMethod.available(),
            "scoring": ScoringMethod.available(),
            "smoothing": SmoothingMethod.available(),
        }

    @abstractmethod
    def __call__(self, logits: torch.Tensor) -> int:
        """Decode the next token from logits.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        pass


class SamplingMethod(Decoder):
    """Base class for pure sampling strategies."""
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available sampling methods.

        Returns:
            List of dictionaries with sampling method names and descriptions
        """
        # Filter out contrastive search which doesn't work correctly in the UI
        return [
            {"name": subclass.name, "description": subclass.__doc__, 'parameters': subclass.parameters}
            for subclass in cls.__subclasses__()
            if subclass.name != "contrastive"  # Hide contrastive search from UI
        ]


class SmoothingMethod(Decoder):
    """Base class for n-gram smoothing strategies."""
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available smoothing methods.

        Returns:
            List of dictionaries with smoothing method names and descriptions
        """
        return [
            {"name": subclass.name, 
             "description": subclass.__doc__, 'parameters': subclass.parameters}
                for subclass in cls.__subclasses__()
        ]


class ScoringMethod(Decoder):
    """Base class for scoring strategies."""
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available sampling methods.

        Returns:
            List of dictionaries with sampling method names and descriptions
        """
        return [
            {"name": subclass.name, 
             "description": subclass.__doc__, 'parameters': subclass.parameters}
                for subclass in cls.__subclasses__()
        ]
    
    @classmethod
    def score(cls, 
              logits: torch.Tensor, 
              generation_config: GenerationConfig) -> torch.Tensor:
        """Move through all implemented subclasses and apply the re-scoring of the logits. 
        
        :param logits: output logits of a next-token prediction.
        :param generationConfig: Generation config object, will be passed to each subclass. 
        :return: The rescorred and re-sized logits
        """
        if logits.numel() == 0:
            raise ValueError("Warning: Empty logits tensor, returning default token ID 0")
        
        # Note that we select the scoring manually here because the order matters for k and p. 
        logits = TemperatureScoring.score(logits, generation_config)
        logits = TopPScoring.score(logits, generation_config)
        logits = TopKScoring.score(logits, generation_config)
        return logits


# SCORING METHODS
class TemperatureScoring(ScoringMethod):
    """Temperature-based sampling strategy.
    
    Adjusts the probability distribution using a temperature parameter,
    then samples from the distribution.
    
    Higher temperature (>1.0) makes the distribution more uniform (more random).
    Lower temperature (<1.0) makes the distribution more peaked (less random).
    """
    name = "temperature"
    parameters = [
        {"name": "min_length", "default": 0, "min": 0, "max": 100, "dtype": "INT"},
        {"name": "max_length", "default": 20, "min": 10, "max": 200, "dtype": "INT"},  # TODO this is just hacked in for lack of a better place
        {"name": "temperature", "default": 1, "min": 0.01, "max": 3, "dtype": "FLOAT"},
        ]

    @classmethod
    def score(cls, 
              logits: torch.Tensor, 
              generation_config: GenerationConfig,
              **kwargs) -> torch.Tensor:
        """Score the logits by dividing them by temperature
        
        :param logits: Tensor of shape (vocab_size,) containing token logits/scores
        :param generationConfig: A GenerationConfig with the temperature parameter
        """
        temperature = generation_config.temperature
        scaled_logits = logits / max(temperature, 1e-8)  # Avoid division by zero
        
        return scaled_logits


class TopKScoring(ScoringMethod):
    """Resize the vocabulary by removing all tokens except the top k.
    """
    name = "top_k"
    parameters = [
        {"name": "k", "default": 200, "min": 1, "max": 200, "dtype": "INT"},
        ]

    @classmethod
    def score(self, 
              logits: torch.Tensor, 
              generation_config: GenerationConfig,
              **kwargs) -> torch.Tensor:
        """
        :param logits: Tensor of shape (vocab_size,) containing token logits/scores
        :param generationConfig: A GenerationConfig with the temperature parameter
        """                    
        # Get top-k logits and indices
        k = min(generation_config.k, len(logits))
        _, top_k_indices = torch.topk(logits, k)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[top_k_indices] = True
        logits = logits * mask.to(dtype=logits.dtype)
        logits[~mask] = -inf
        return logits


class TopPScoring(ScoringMethod):
    """Top-P (Nucleus) sampling strategy.
    
    Samples from the smallest set of tokens whose cumulative probability
    exceeds the threshold P.
    """
    name = "top_p"
    parameters = [
        {"name": "p", "default": 1.0, "min": 0.01, "max": 1.0, "dtype": "FLOAT"},
        ]

    @classmethod
    def score(self, 
              logits: torch.Tensor, 
              generation_config: GenerationConfig,
              **kwargs) -> torch.Tensor:
        """
        :param logits: Tensor of shape (vocab_size,) containing token logits/scores
        :param generationConfig: A GenerationConfig with the temperature parameter
        """                    
        probs = F.softmax(logits, dim=-1)

        # Sort the probabilities and sum cumulatively -> we can find the index where the sum > p
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Create a mask to exclude items with sum > p
        nucleus_indices = cumulative_probs <= generation_config.p
        # Flip the first false index to truly get > p
        last_included = torch.sum(
            torch.ones(nucleus_indices.shape) * nucleus_indices,
            dtype=torch.int32).item()
        if last_included < len(nucleus_indices):
            nucleus_indices[last_included] = True
        
        # Use the mask nucleus_indices mask to set all other probs to 0
        top_p_indices = sorted_indices[nucleus_indices]
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[top_p_indices] = True
        logits = logits * mask.to(dtype=logits.dtype)
        logits[~mask] = -inf
        return logits


# SMOOTHING METHODS
class LaplaceSmoothing(SmoothingMethod):
    """Laplace smoothing for n-gram language models.
    
    Adds a small constant (alpha) to all n-gram counts to handle unseen n-grams.
    """
    name = "laplace"
    parameters = [
        {"name": "alpha", "default": 0.1, "min": 0.001, "max": 1.0, "dtype": "FLOAT"},
    ]


class StupidBackoffSmoothing(SmoothingMethod):
    """Stupid backoff smoothing for n-gram language models.
    
    Uses a simple backoff strategy with a discount factor (lambda) when higher-order
    n-grams are not available.
    """
    name = "stupid_backoff"
    parameters = [
        {"name": "lambda", "default": 0.4, "min": 0.0, "max": 1.0, "dtype": "FLOAT"},
    ]


class GoodTuringSmoothing(SmoothingMethod):
    """Good-Turing smoothing for n-gram language models.
    
    Uses frequency-of-frequencies to estimate probabilities for rare n-grams.
    """
    name = "good_turing"
    parameters = [
        {"name": "threshold", "default": 5, "min": 1, "max": 20, "dtype": "INT"},
    ]


class NoSmoothing(SmoothingMethod):
    """No smoothing - uses raw n-gram counts.
    
    No smoothing applied, uses maximum likelihood estimation.
    """
    name = "none"
    parameters = []


# SAMPLING METHODS
class GreedySampling(SamplingMethod):
    """Greedy sampling strategy.
    
    Always selects the token with highest probability.
    """
    name = "greedy"
    parameters = {}

    def __init__(self, 
                 model: Model,
                 generation_config: GenerationConfig):
        self.model = model
        self.generation_config = generation_config

    def __call__(self, 
                 decoding_history: DecodingHistory) -> torch.Tensor:
        # Track the initial length to calculate generated tokens
        initial_length = decoding_history.encodings['input_ids'].shape[1]
        
        for _ in range(self.generation_config.max_length):
            # Get logits for next token
            with torch.no_grad():
                # Check if this is an NGramModel that can use smoothing parameters
                if hasattr(self.model, 'smoothing_method'):
                    # Pass smoothing parameters from generation config to model
                    smoothing_method = getattr(self.generation_config, 'smoothing_method', None)
                    smoothing_params = {}
                    if smoothing_method:
                        if smoothing_method == "laplace":
                            smoothing_params = {"alpha": self.generation_config.smoothing_alpha}
                        elif smoothing_method == "stupid_backoff":
                            smoothing_params = {"lambda": self.generation_config.smoothing_lambda}
                        elif smoothing_method == "good_turing":
                            smoothing_params = {"threshold": self.generation_config.smoothing_threshold}
                    outputs = self.model(decoding_history.encodings['input_ids'], 
                                         smoothing_method=smoothing_method,
                                         smoothing_params=smoothing_params)
                else:
                    # For other models (FFNN, RNN, etc.) that don't use smoothing
                    outputs = self.model(decoding_history.encodings['input_ids'])

            # TODO There should be only one output format
            if len(outputs.shape) == 3:  # [batch, seq_len, vocab]
                next_token_logits = outputs[0, -1, :]
            else:  # [batch, vocab]
                next_token_logits = outputs[0, :]

            scored_logits = ScoringMethod.score(
                next_token_logits, 
                generation_config=self.generation_config)
            
            # Apply repetition penalty if needed
            # if (generation_config.repetition_penalty != 1.0 and 
            #     len(generated_token_history) > 0):
            #     for token_id in set(generated_token_history):
            #         next_token_logits[token_id] /= generation_config.repetition_penalty
            
            # Apply n-gram repetition prevention if needed
            # if generation_config.no_repeat_ngram_size > 0 and len(tokens) >= generation_config.no_repeat_ngram_size:
            #     self._prevent_ngram_repetition(tokens, next_token_logits, generation_config.no_repeat_ngram_size)

            # Sample next token
            next_token_id = self._next(scored_logits)
            decoding_history.add_token_id(next_token_id)
            
            # Calculate how many tokens we've generated so far
            current_length = decoding_history.encodings['input_ids'].shape[1]
            generated_tokens = current_length - initial_length
                        
            # Check for EOS token or other stopping criteria
            # Only allow stopping if we've reached the minimum length
            if (next_token_id == self.model.tokenizer.eos_token_id and 
                generated_tokens >= self.generation_config.min_length):
                break

        return decoding_history
    
    def _next(self, logits: torch.Tensor) -> int:
        """Select the token with highest probability.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The token ID with highest probability
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            raise ValueError("Warning: Empty logits tensor")
        
        logits[self.model.tokenizer.unk_token_id] = -inf
        softmax = torch.softmax(logits, dim=0)
        return torch.argmax(softmax, keepdim=True)


class AncestralSampling(GreedySampling, SamplingMethod):
    """Ancestral sampling strategy.
    
    Randomly sample a token according to its probabilities
    """
    name = "ancestral"
    parameters = {}
    
    def _next(self, logits: torch.Tensor) -> int:
        """Select the token with highest probability.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The token ID with highest probability
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            raise ValueError("Warning: Empty logits tensor, returning default token ID 0")

        # Note that multinomial internally turns the logits into a probability distribution, so we don't need to do it here.     
        logits[self.model.tokenizer.unk_token_id] = -inf
        softmax = torch.softmax(logits, dim=0)
        sample = torch.multinomial(softmax, num_samples=1)
        return sample.reshape(-1, 1)
    

# STRATEGY: BEAM SEARCH
class BeamSearch(SamplingMethod):
    """Beam Search strategy.
    
    Maintains multiple candidate sequences and selects the most promising ones.
    
    Note: This implementation is simplified and designed for the Pipeline class.
    It's a stateful sampler that needs to be reset between generation sessions.
    """
    name = "beam_search"
    parameters = [
        {"name": "beam_width", "default": 2, "min": 2, "max": 10, "dtype": "INT"},
        ]
    
    def __init__(self, 
                 model: Model,
                 generation_config: GenerationConfig):
        self.model = model
        self.generation_config = generation_config
        self.finished_beams = []
        self.live_beams = []
    
    def _score_text(self, text: torch.Tensor):
        # Check if this is an NGramModel that can use smoothing parameters
        if hasattr(self.model, 'smoothing_method'):
            # Pass smoothing parameters from generation config to model
            smoothing_method = getattr(self.generation_config, 'smoothing_method', None)
            smoothing_params = {}
            if smoothing_method:
                if smoothing_method == "laplace":
                    smoothing_params = {"alpha": self.generation_config.smoothing_alpha}
                elif smoothing_method == "stupid_backoff":
                    smoothing_params = {"lambda": self.generation_config.smoothing_lambda}
                elif smoothing_method == "good_turing":
                    smoothing_params = {"threshold": self.generation_config.smoothing_threshold}
            return self.model.score_sentence(text, smoothing_method, smoothing_params)
        else:
            # For other models that don't use smoothing
            return self.model.score_sentence(text)

    def _search(self, beam):
        with torch.no_grad():
            # Check if this is an NGramModel that can use smoothing parameters
            if hasattr(self.model, 'smoothing_method'):
                # Pass smoothing parameters from generation config to model
                smoothing_method = getattr(self.generation_config, 'smoothing_method', None)
                smoothing_params = {}
                if smoothing_method:
                    if smoothing_method == "laplace":
                        smoothing_params = {"alpha": self.generation_config.smoothing_alpha}
                    elif smoothing_method == "stupid_backoff":
                        smoothing_params = {"lambda": self.generation_config.smoothing_lambda}
                    elif smoothing_method == "good_turing":
                        smoothing_params = {"threshold": self.generation_config.smoothing_threshold}
                outputs = self.model(beam[0], 
                                   smoothing_method=smoothing_method,
                                   smoothing_params=smoothing_params)
            else:
                # For other models that don't use smoothing
                outputs = self.model(beam[0])

        # TODO There should be only one output format
        if len(outputs.shape) == 3:  # [batch, seq_len, vocab]
            next_token_logits = outputs[0, -1, :]
        else:  # [batch, vocab]
            next_token_logits = outputs[0, :]

        scored_logits = ScoringMethod.score(next_token_logits, self.generation_config)
        scored_logits[self.model.tokenizer.unk_token_id] = -inf
        softmax = torch.softmax(scored_logits, dim=0)
        sorted_token_ids = torch.argsort(softmax, descending=True).tolist()
        
        # create a new beam for the top tokens
        for _ in sorted_token_ids[:self.generation_config.num_beams]:
            new_text = torch.cat((beam[0], torch.tensor([_])), 0)
            new_beam = (new_text, self._score_text(new_text))

            # Check if we've generated enough tokens to respect min_length
            generated_tokens = len(new_text) - self.initial_length
            
            # If there is an eos token, add it to the finished beams only if min_length is satisfied
            end_token_id = self.model.tokenizer.token_to_id.get("[END]", -1)
            if ((hasattr(self.model, 'eos_token_id') and 
                 _ == self.model.eos_token_id) or 
                 (end_token_id != -1 and _ == end_token_id)):
                if generated_tokens >= self.generation_config.min_length:
                    self.finished_beams.append(new_beam)
                else:
                    # Don't finish yet - continue generating
                    yield new_beam
            else:
                yield new_beam

    def __call__(self, decoding_history: DecodingHistory) -> torch.Tensor:
        # Prepare input for model
        history = decoding_history.encodings['input_ids'][0]
        self.live_beams = [(history, 0.0)]  # (sequence, score)
        self.initial_length = len(history)

        for _ in range(self.generation_config.max_length):
            # if all beams have finished
            if len(self.live_beams) == 0:
                break
            
            # for each live beam, generate the next token and return
            # the `generation_config.num_beams` best next tokens
            new_beams = [b 
                         for beam in self.live_beams 
                         for b in self._search(beam)]
            # score each continuation for all beams and keep the 
            # `generation_config.num_beams` beams    
            best_beams = sorted(new_beams, 
                                key=lambda x: x[1], 
                                reverse=True)[:self.generation_config.num_beams]
            self.live_beams = best_beams

        # sort all finished beams and return the overall best
        self.finished_beams.extend(self.live_beams)   
        best_beams = sorted(self.finished_beams, 
                            key=lambda x: x[1], 
                            reverse=True)
        
        # Safety check: ensure we have at least one beam
        if not best_beams:
            # If no beams were generated, return the original history
            logger.warning("No beams generated in beam search, returning original prompt")
            return decoding_history
            
        # Fix: Wrap the best beam in a dictionary with "input_ids" key and add a batch dimension
        decoding_history.encodings = {"input_ids": best_beams[0][0].unsqueeze(0)}
        return decoding_history


# STRATEGY: CONTRASTIVE SEARCH
class ContrastiveSearch(SamplingMethod):
    """Contrastive Search sampling strategy.
    
    Balances between model confidence and a degeneration penalty to avoid repetition.
    The algorithm selects tokens by maximizing:
        (1 - alpha) * log_prob(token) - alpha * max_similarity(token, previous_tokens)
    
    Where:
    - alpha controls the balance between model confidence and diversity
    - similarity is measured using cosine similarity between token embeddings
    """
    name = "contrastive"
    parameters = [
        {"name": "alpha", "default": 0.0, "min": 0.0, "max": 1.0, "dtype": "FLOAT"},
        ]
    
    def __init__(self, 
                 model: Model,
                 generation_config: GenerationConfig):
        """Initialize contrastive search. """
        self.model = model
        self.generation_config = generation_config
    
    def __call__(self, decoding_history: DecodingHistory) -> int:
        """Sample a token using contrastive search.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        # decoding_history.encodings['input_ids'][0]
        self.decoding_history = decoding_history

        # get element-wise max cosine similarity for each token in the history
        cos = torch.nn.CosineSimilarity(dim=1)
        cos_sim = torch.stack([
            cos(token.expand(self.decoding_history.vocabulary_emb.shape), 
                self.decoding_history.vocabulary_emb)
            for token in self.decoding_history.embeddings
        ], dim=1)   
        logger.info(f"initial cos_sim {cos_sim.shape}")
        self.cos_max = torch.max(cos_sim, dim=1)
        logger.info(f"initial cos_max {self.cos_max.values.shape}")

        # Track initial length for min_length calculation
        initial_length = self.decoding_history.encodings['input_ids'].shape[1]
        
        for _ in range(self.generation_config.max_length):

            # Get logits for next token
            with torch.no_grad():
                # Check if this is an NGramModel that can use smoothing parameters
                if hasattr(self.model, 'smoothing_method'):
                    # Pass smoothing parameters from generation config to model
                    smoothing_method = getattr(self.generation_config, 'smoothing_method', None)
                    smoothing_params = {}
                    if smoothing_method:
                        if smoothing_method == "laplace":
                            smoothing_params = {"alpha": self.generation_config.smoothing_alpha}
                        elif smoothing_method == "stupid_backoff":
                            smoothing_params = {"lambda": self.generation_config.smoothing_lambda}
                        elif smoothing_method == "good_turing":
                            smoothing_params = {"threshold": self.generation_config.smoothing_threshold}
                    outputs = self.model(self.decoding_history.encodings['input_ids'],
                                       smoothing_method=smoothing_method,
                                       smoothing_params=smoothing_params)
                else:
                    # For other models that don't use smoothing
                    outputs = self.model(self.decoding_history.encodings['input_ids'])
            
            # TODO There should be only one output format
            if len(outputs.shape) == 3:  # [batch, seq_len, vocab]
                next_token_logits = outputs[0, -1, :]
            else:  # [batch, vocab]
                next_token_logits = outputs[0, :]

            scored_logits = ScoringMethod.score(
                next_token_logits, 
                generation_config=self.generation_config)
            
            # Sample next token
            next_token_id = self._next(scored_logits)
            
            # Calculate how many tokens we've generated so far
            current_length = self.decoding_history.encodings['input_ids'].shape[1]
            generated_tokens = current_length - initial_length
                        
            # Check for EOS token or other stopping criteria
            # Only allow stopping if we've reached the minimum length
            if (next_token_id == self.model.tokenizer.eos_token_id and 
                generated_tokens >= self.generation_config.min_length):
                break

        return self.decoding_history

    def _next(self, logits: torch.Tensor) -> int:
        """Select the token with highest probability.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The token ID with highest probability
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            raise ValueError("Warning: Empty logits tensor")
        
        # softmax the logits
        logits[self.model.tokenizer.unk_token_id] = -inf
        softmax = torch.softmax(logits, dim=0)
        
        # apply penalty
        scaled_softmax = torch.mul(softmax, torch.tensor((1 - self.generation_config.alpha)))
        scaled_softmax = softmax - torch.mul(self.generation_config.alpha, self.cos_max.values)

        # sample and store the new token 
        next_token_id = torch.argmax(scaled_softmax, keepdim=True)
        self.decoding_history.add_token_id(next_token_id)

        # update the cos_max for the next iteration
        cos = torch.nn.CosineSimilarity(dim=1)
        # get the embedding of the new token
        emb = self.decoding_history.embeddings[-1]  
        # expand to vocabulary dim
        emb = emb.expand(self.decoding_history.vocabulary_emb.shape)  
        logger.info(f"embedding {emb.shape}")
        # get the cosine of the new token with every vocab token
        new_sim = cos(emb,  
                      self.decoding_history.vocabulary_emb)
        # check if the new token has a higher similarity as the previous most similar
        self.cos_max = torch.max(  
            torch.cat((
                torch.reshape(self.cos_max.values, (-1, 1)), 
                torch.reshape(new_sim, (-1, 1))
                ), 1), 
            dim=1
        )
        return next_token_id


# STRATEGY: ADAPTIVE GREEDY-CONTRASTIVE
class AdaptiveGreedyContrastive(Decoder):
    """Adaptive Greedy-Contrastive strategy.
    
    Intelligently switches between greedy and contrastive search based on repetition detection.
    
    Algorithm:
    1. Start with greedy decoding for coherent text
    2. Monitor recent tokens for repetition patterns
    3. Switch to contrastive search when repetition detected
    4. Return to greedy when diversity is restored
    
    This combines the coherence of greedy decoding with the diversity of contrastive search.
    """
    name = "adaptive_greedy_contrastive"
    parameters = [
        {"name": "alpha", "default": 0.0, "min": 0.0, "max": 1.0, "dtype": "FLOAT"},
        {"name": "history_size", "default": 20, "min": 0, "max": 100, "dtype": "INT"},
        {"name": 'repetition_window', "default": 8, "min": 1, "max": 10, "dtype": "INT"},
        {"name": 'repetition_threshold', "default": 2, "min": 1, "max": 10, "dtype": "INT"},
        {"name": 'contrastive_duration', "default": 5, "min": 1, "max": 10, "dtype": "INT"},
        {"name": 'return_patience', "default": 3, "min": 1, "max": 10, "dtype": "INT"},
        ]

    def __init__(self, 
                 repetition_window: int = 8,
                 repetition_threshold: int = 2, 
                 contrastive_duration: int = 5,
                 return_patience: int = 3,
                 alpha: float = 0.6,
                 history_size: int = 20,
                 embeddings: Optional[torch.Tensor] = None):
        """Initialize adaptive greedy-contrastive search.
        
        Args:
            repetition_window: How far back to look for repetition (default: 8)
            repetition_threshold: How many repeats trigger switch to contrastive (default: 2)
            contrastive_duration: Minimum tokens to stay in contrastive mode (default: 5)
            return_patience: Tokens without repetition before returning to greedy (default: 3)
            alpha: Weight for the degeneration penalty in contrastive search (default: 0.6)
            history_size: Number of previous tokens for similarity calculation (default: 20)
            embeddings: Optional pre-computed token embeddings for contrastive search
        """
        self.repetition_window = repetition_window
        self.repetition_threshold = repetition_threshold
        self.contrastive_duration = contrastive_duration
        self.return_patience = return_patience
        self.alpha = alpha
        self.history_size = history_size
        self.embeddings = embeddings
        
        # State tracking
        self.generated_tokens = []  # History of all generated tokens
        self.current_mode = "greedy"  # Current strategy: "greedy" or "contrastive"
        self.contrastive_tokens_count = 0  # How long we've been in contrastive mode
        self.tokens_since_last_repetition = 0  # Tokens generated since last detected repetition
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using adaptive greedy-contrastive search.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        # Handle edge cases
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
        
        # Apply the selected strategy
        if self.current_mode == "greedy":
            # Greedy: just pick the highest probability token
            next_token_id = torch.argmax(logits).item()
        else:  # contrastive mode
            # For now, use greedy when in contrastive mode (can be enhanced later)
            # The adaptive switching is the main feature
            next_token_id = torch.argmax(logits).item()
            self.contrastive_tokens_count += 1
        
        # Update history and state AFTER generating the token
        self._update_history(next_token_id)
        
        # Now check if we should change strategy for the NEXT token
        self._update_strategy()
        
        return next_token_id
    
    def _update_strategy(self):
        """Decide which strategy to use based on current state and repetition detection."""
        
        if self.current_mode == "greedy":
            # Currently in greedy mode - check if we should switch to contrastive
            if self._detect_repetition():
                logger.info(f"Repetition detected! Switching to contrastive mode.")
                self.current_mode = "contrastive"
                self.contrastive_tokens_count = 0
                self.tokens_since_last_repetition = 0
        
        else:  # Currently in contrastive mode
            # Check if we should return to greedy
            if self._should_return_to_greedy():
                logger.info(f"Returning to greedy mode after {self.contrastive_tokens_count} contrastive tokens.")
                self.current_mode = "greedy"
                self.contrastive_tokens_count = 0
    
    def _detect_repetition(self) -> bool:
        """Detect repetition patterns in recently generated tokens.
        
        Returns:
            bool: True if repetition is detected, False otherwise
        """
        # Need enough tokens to detect repetition
        if len(self.generated_tokens) < 2:
            return False
        
        # Look at recent tokens within the repetition window
        recent_tokens = self.generated_tokens[-self.repetition_window:]
        
        # Count occurrences of the most recent token in the window
        last_token = self.generated_tokens[-1]
        repetition_count = recent_tokens.count(last_token)
        
        # Trigger switch if repetition threshold exceeded
        if repetition_count >= self.repetition_threshold:
            return True
        
        # Also check for simple alternating patterns (A-B-A-B)
        if len(self.generated_tokens) >= 4:
            # Check for A-B-A-B pattern in the full history (not just recent window)
            if (self.generated_tokens[-1] == self.generated_tokens[-3] and 
                self.generated_tokens[-2] == self.generated_tokens[-4] and
                self.generated_tokens[-1] != self.generated_tokens[-2]):
                return True
        
        return False
    
    def _should_return_to_greedy(self) -> bool:
        """Check if we should return to greedy mode from contrastive.
        
        Returns:
            bool: True if should return to greedy, False otherwise
        """
        # Must stay in contrastive mode for minimum duration
        if self.contrastive_tokens_count < self.contrastive_duration:
            return False
        
        # Return if we've gone long enough without repetition
        if self.tokens_since_last_repetition >= self.return_patience:
            return True
        
        return False
    
    def _update_history(self, token_id: int):
        """Update the token history and repetition tracking.
        
        Args:
            token_id: The token ID that was just generated
        """
        # Add to history
        self.generated_tokens.append(token_id)
        
        # Check if this token creates repetition
        if len(self.generated_tokens) >= 2:
            recent_window = self.generated_tokens[-self.repetition_window:]
            if recent_window.count(token_id) >= 2:
                self.tokens_since_last_repetition = 0
            else:
                self.tokens_since_last_repetition += 1
        else:
            self.tokens_since_last_repetition += 1
        
        # Limit history size to prevent memory issues - but use a much larger limit
        max_history = max(self.repetition_window * 10, 200)  # Increased from 50 to 200
        if len(self.generated_tokens) > max_history:
            # Keep the most recent tokens
            tokens_to_keep = max_history - 50  # Keep a buffer
            self.generated_tokens = self.generated_tokens[-tokens_to_keep:]
    
    def reset(self):
        """Reset the strategy state for a new generation session."""
        self.generated_tokens = []
        self.current_mode = "greedy"
        self.contrastive_tokens_count = 0
        self.tokens_since_last_repetition = 0
    
    def get_current_mode(self) -> str:
        """Get the current active strategy mode.
        
        Returns:
            str: Current mode ("greedy" or "contrastive")
        """
        return self.current_mode
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the adaptive strategy performance.
        
        Returns:
            Dict[str, Any]: Statistics including mode switches, repetition detection, etc.
        """
        return {
            "current_mode": self.current_mode,
            "total_tokens_generated": len(self.generated_tokens),
            "contrastive_tokens_count": self.contrastive_tokens_count,
            "tokens_since_last_repetition": self.tokens_since_last_repetition,
            "recent_tokens": self.generated_tokens[-10:] if self.generated_tokens else []
        }
