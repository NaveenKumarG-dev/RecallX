from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased",
    use_fast=True
)


def create_chunks(document, chunk_size=300, overlap=50):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value")

    text = document["text"]

    encoded = tokenizer( fffff
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False
    )

    tokens = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    step_size = chunk_size - overlap

    for start in range(0, len(tokens), step_size):

        end = min(start + chunk_size, len(tokens))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        yield {
            "chunk_id": f"{document['_id']}_chunk_{start // step_size}",
            "document_id": document["_id"],
            "start_token": start,
            "end_token": end,
            "start_char": start_char,
            "end_char": end_char,
            "token_count": end - start,
            "text": text[start_char:end_char]
        }

        if end == len(tokens):
            break