from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

text = "Artificial Intelligence is fascinating!"

encoded = tokenizer(
    text,
    add_special_tokens=False,
    return_offsets_mapping=True
)

print("Token IDs:", encoded["input_ids"])
print("Offsets:", encoded["offset_mapping"])

tokens = tokenizer.convert_ids_to_tokens(
    encoded["input_ids"]
)

for token, (start, end) in zip(
    tokens, encoded["offset_mapping"]
):
    print(
        f"Token: {token} | "
        f"Offset: ({start}, {end}) | "
        f"Original: {text[start:end]}"
    )