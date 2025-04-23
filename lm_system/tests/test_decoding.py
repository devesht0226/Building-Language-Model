

def test_greedy():
    pipeline = Pipeline(config)
    # TODO split into multiple test
    # Set different decoders for testing
    print("Greedy decoding:")
    pipeline.set_decoder("greedy")
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nSampling with temperature:")
    pipeline.set_decoder("sampling", {"temperature": 0.7})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nTop-K sampling:")
    pipeline.set_decoder("top_k", {"k": 50, "temperature": 0.8})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nTop-P (nucleus) sampling:")
    pipeline.set_decoder("top_p", {"p": 0.9, "temperature": 0.8})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nMultiple outputs:")
    outputs = pipeline("Hello, world!", num_outputs=3)
    for i, output in enumerate(outputs):
        print(f"Output {i+1}: {output}")