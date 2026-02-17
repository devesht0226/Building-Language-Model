from fastapi.testclient import TestClient

from lm_system.main import app

client = TestClient(app)


def test_read_main():
    response = client.get("/")
    assert response.status_code == 200
    assert "name" in response.json()


def test_read_config():
    response = client.get("/config")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "tokenizers" in data
    assert "generation_options" in data
    assert "configurations" in data
    assert "models" in data["configurations"]
    assert "tokenizers" in data["configurations"]
    assert "scoring" in data["generation_options"]
    assert "strategies" in data["generation_options"]
    assert isinstance(data["models"], list)
    assert isinstance(data["tokenizers"], list)
    assert isinstance(data["datasets"], list)
    assert isinstance(data["configurations"], dict)


def test_read_generate():
    response = client.post(
        "/generate/",
        json={"generate": {
                "trained_model_name": "ngram-2-shakespeare-whitespace-shakespeare-986-laplace-986-mmap",
                "prompt": "To be or not"
            },
            "generation_config": {
                "max_length": 20,
                "min_length": 5
            }},
    )
    assert response.status_code == 200
    assert "output" in response.json()
