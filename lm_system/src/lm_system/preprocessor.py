""" Various preprocessor classes. 
Each preprocessor should inherit from `Preprocessor` and declare a `preprocessor_name`

Get a preprocessor object to instantizate from PREPROCESSORS given the name string. 
TODO
"""

def verbatim_preprocessor(text: str):
    return text


PREPROCESSORS = {
    "verbatim_preprocessor": verbatim_preprocessor
}