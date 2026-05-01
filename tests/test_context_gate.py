from types import SimpleNamespace

from query.medical.context_gate import (
    extract_payload_text,
    query_keywords,
    select_relevant_context,
)


def point(score, payload):
    return SimpleNamespace(score=score, payload=payload, id=payload.get("id", "test-id"))


def test_select_relevant_context_accepts_matching_dataset_context():
    points = [
        point(
            0.82,
            {
                "page_content": "Panadol co tac dung giam dau dau va ha sot. Luu y doc huong dan su dung.",
                "metadata": {"file_name": "panadol"},
            },
        )
    ]

    selection = select_relevant_context(
        points,
        "Panadol giam dau dau nhu the nao?",
        similarity_threshold=0.55,
    )

    assert selection.accepted is True
    assert selection.contexts
    assert selection.sources == ["panadol"]
    assert "panadol" in selection.matched_keywords


def test_select_relevant_context_rejects_out_of_dataset_query():
    points = [
        point(
            0.78,
            {
                "page_content": "Thuoc ho co the giup long dom trong viem phe quan.",
                "metadata": {"file_name": "cough_medicine"},
            },
        )
    ]

    selection = select_relevant_context(
        points,
        "Thong tin moi nhat ve dich Marburg tai Chau Phi thang 4 nam 2024",
        similarity_threshold=0.55,
    )

    assert selection.accepted is False
    assert "marburg" in selection.missing_keywords
    assert selection.contexts == []


def test_extract_payload_text_supports_langchain_qdrant_payload_shape():
    rag_point = point(
        0.9,
        {
            "page_content": "Noi dung duoc upload bang QdrantVectorStore.",
            "metadata": {"file_name": "sample"},
        },
    )

    assert extract_payload_text(rag_point) == "Noi dung duoc upload bang QdrantVectorStore."


def test_query_keywords_normalizes_vietnamese_accents_and_stopwords():
    assert query_keywords("Tôi bị ho và đau đầu") == ["ho", "dau"]
