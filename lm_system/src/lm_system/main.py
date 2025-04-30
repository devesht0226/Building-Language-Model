from fastapi import FastAPI

app = FastAPI()

@app.get("/generate")
async def generate(configuration):
    # TODO implement
    configuration["trained_model_name"]
    configuration["generation_config"] # k, p, sampling, beams, ....
    p = Pipeline(trained_model_name, generation_config)
    generated_text = ""
    return generated_textx
     

@app.get("/config")
async def config():
    return configuration_options

