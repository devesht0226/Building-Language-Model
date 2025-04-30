# src/lm_system/decoding/sampling.py
from typing import List, Dict, Any, Optional
from abc import ABC, abstractmethod

class Sampling(ABC):
    """Base class for sampling strategies"""
    sampling_name = None
    
    @classmethod
    def get(cls, sampling_name: str) -> 'Sampling':
        """Return an instance of the Sampling subclass with the matching name"""
        for sampling_cls in cls.__subclasses__():
            if sampling_name == sampling_cls.sampling_name:
                return sampling_cls()
        raise ValueError(f"No registered sampling method with the name {sampling_name}")
    
    @classmethod
    def available(cls) -> List[str]:
        """Return a list of available sampling methods"""
        return [sampling_cls.sampling_name 
                for sampling_cls in cls.__subclasses__()
                if sampling_cls.is_available()]
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if this sampling method is available"""
        return True
    
    @abstractmethod
    def get_config_updates(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Get dictionary of generation config updates for this sampling method"""
        pass

class GreedyDecoding(Sampling):
    """Greedy decoding - always select the most likely token"""
    sampling_name = "greedy"
    
    def get_config_updates(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "do_sample": False,
        }

class TemperatureSampling(Sampling):
    """_summary_

    :param Sampling: _description_
    :return: _description_
    """
    sampling_name = "sampling"
    
    def get_config_updates(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        return {
            "do_sample": True,
            "temperature": params.get("temperature", 1.0),
        }

class TopKSampling(Sampling):
    """Sample from the top-k most likely tokens"""
    sampling_name = "top_k"
    
    def get_config_updates(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        return {
            "do_sample": True,
            "temperature": params.get("temperature", 1.0),
            "top_k": params.get("k", 50),
        }

class TopPSampling(Sampling):
    """Sample from the smallest set of tokens whose cumulative probability exceeds p"""
    sampling_name = "top_p"
    
    def get_config_updates(self, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        return {
            "do_sample": True, 
            "temperature": params.get("temperature", 1.0),
            "top_p": params.get("p", 0.9),
        }