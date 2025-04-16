import lm_system.settings as cfg
from typing import List
from abc import ABC
import re


class Sampling(ABC):
    """Baseclass for sampling from probability distributions
    """
    @classmethod
    def get(cls, sampling_name) -> List[str]:
        """ Getter. Return a new instance of the `Sampling` subclass
        with the matching `sampling_name`
        """
        for sampling in cls.__subclasses__():
            if sampling_name == sampling.sampling_name: 
                return sampling()
        raise ValueError(f"No registered sampling method with the name {sampling_name}")

    @classmethod
    def available(cls) -> bool:
        return [sampling.sampling_name 
                for sampling in cls.__subclasses__()
                if sampling.is_available()]
    

class GreedyDecoding(Sampling):
    """TODO"""
    sampling_name = "greedy"
    