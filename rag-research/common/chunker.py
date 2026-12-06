
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)


def create_chunks(document, chunk_size=300, overlap=50):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    tokens = tokenizer.encode(
        document["text"],
        add_special_tokens=False,
        verbose=False
    )

    step_size = chunk_size - overlap

    for start in range(0, len(tokens), step_size):

        end = min(start + chunk_size, len(tokens))

        chunk_tokens = tokens[start:end]

        yield {
            "chunk_id": f"{document['_id']}_chunk_{start // step_size}",
            "document_id": document["_id"],
            "start_token": start,
            "end_token": end,
            "text": tokenizer.decode(chunk_tokens)
        }
