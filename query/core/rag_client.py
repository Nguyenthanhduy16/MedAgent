import os
from urllib.parse import urlparse

from dotenv import load_dotenv
from qdrant_client import QdrantClient

# Load project-level .env
env_path = os.path.join(os.path.dirname(__file__), "../../.env")
load_dotenv(dotenv_path=env_path)


def get_rag_client():
    """
    Create a Qdrant client from environment variables.

    Local Qdrant instances usually do not require an API key.
    """
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    if not qdrant_url:
        raise ValueError(
            "QDRANT_URL khong duoc tim thay trong file .env. "
            "Vui long kiem tra file .env trong thu muc project."
        )

    parsed_url = urlparse(qdrant_url)
    is_local_qdrant = parsed_url.hostname in {"localhost", "127.0.0.1", "::1"}

    if not qdrant_api_key and not is_local_qdrant:
        raise ValueError(
            "QDRANT_API_KEY khong duoc tim thay trong file .env. "
            "Vui long kiem tra file .env hoac su dung Qdrant local neu khong can API key."
        )

    client_kwargs = {"url": qdrant_url, "timeout": 60}
    if qdrant_api_key:
        client_kwargs["api_key"] = qdrant_api_key

    return QdrantClient(**client_kwargs)
