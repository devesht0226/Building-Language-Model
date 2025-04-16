from typing import List

class Pipeline:
    """A pipeline that assembles all components for decoding"""

    def __init__(self, configuration):
        """Instantiate the model from the configuration

        :param configuration: _description_
        """
        pass

    def decoders():
        """ Set the decoders. 
        Since the decoding is independent of model weights or pre/post processing, 
        we do not need to instantiate the models again if only the decoders change. 
        """
        pass

    def __call__(self, prompt: str) -> List[str]:
        """Run the pipeline on the prompt to generate one or multiple output stings.
        """
        # Decoding loop
        pass


if __name__ == "__main__":
    pass