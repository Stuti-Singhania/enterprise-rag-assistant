"""Unit tests for Hugging Face embedding configuration."""

import pytest

from backend.app.rag import embeddings


class FakeHuggingFaceEmbeddings:
    """Mock embedding class that records initialization arguments."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_default_embedding_configuration(monkeypatch):
    monkeypatch.setattr(
        embeddings,
        "HuggingFaceEmbeddings",
        FakeHuggingFaceEmbeddings,
    )

    model = embeddings.get_embeddings()

    assert model.kwargs["model_name"] == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    assert model.kwargs["model_kwargs"] == {"device": "cpu"}

    assert model.kwargs["encode_kwargs"] == {
        "normalize_embeddings": True,
    }

    assert model.kwargs["query_encode_kwargs"] == {
        "normalize_embeddings": True,
    }

    assert model.kwargs["cache_folder"] is None
    assert model.kwargs["show_progress"] is False


def test_custom_model_configuration(monkeypatch, tmp_path):
    monkeypatch.setattr(
        embeddings,
        "HuggingFaceEmbeddings",
        FakeHuggingFaceEmbeddings,
    )

    cache_path = tmp_path / "models"

    model = embeddings.get_embeddings(
        model_name="custom/embedding-model",
        device="cpu",
        normalize_embeddings=False,
        cache_folder=cache_path,
    )

    assert model.kwargs["model_name"] == "custom/embedding-model"
    assert model.kwargs["model_kwargs"] == {"device": "cpu"}

    assert model.kwargs["encode_kwargs"] == {
        "normalize_embeddings": False,
    }

    assert model.kwargs["query_encode_kwargs"] == {
        "normalize_embeddings": False,
    }

    assert model.kwargs["cache_folder"] == str(cache_path)


def test_empty_model_name_is_rejected():
    with pytest.raises(ValueError, match="model_name"):
        embeddings.get_embeddings(model_name=" ")


def test_empty_device_is_rejected():
    with pytest.raises(ValueError, match="device"):
        embeddings.get_embeddings(device=" ")


def test_non_boolean_normalization_is_rejected():
    with pytest.raises(ValueError, match="must be a boolean"):
        embeddings.get_embeddings(normalize_embeddings="yes")
