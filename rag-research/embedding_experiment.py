import torch

from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "BAAI/bge-small-en-v1.5"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModel.from_pretrained(MODEL_NAME)

model.eval()

texts = [
    "Dogs are loyal animals.",
    "Puppies are affectionate pets.",
    "Python is a programming language."
]

# Step 1: Tokenization

encoded_input = tokenizer(
    texts,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

print("Input IDs Shape:",
      encoded_input["input_ids"].shape)

print("Attention Mask Shape:",
      encoded_input["attention_mask"].shape)

# Step 2: Transformer forward pass

with torch.no_grad():

    outputs = model(**encoded_input)

    token_embeddings = outputs.last_hidden_state

    print("Token Embeddings Shape:",
          token_embeddings.shape)

    # Step 3: CLS pooling

    sentence_embeddings = token_embeddings[:, 0, :]

print("Sentence Embeddings Shape:",
      sentence_embeddings.shape)

print("\nFirst Embedding (First 10 Dimensions):")
print(sentence_embeddings[0][:10])

import torch.nn.functional as F

print("\nBefore Normalization:")

print(torch.norm(
    sentence_embeddings,
    p=2,
    dim=1
))

normalized_embeddings = F.normalize(
    sentence_embeddings,
    p=2,
    dim=1
)

print("\nAfter Normalization:")

print(torch.norm(
    normalized_embeddings,
    p=2,
    dim=1
))

similarity_matrix = (
    normalized_embeddings
    @ normalized_embeddings.T
)

print("\nSimilarity Matrix:")
print(similarity_matrix)

query = "Which animals are good pets?"

query_instruction = (
    "Represent this sentence for searching "
    "relevant passages: "
)

encoded_query = tokenizer(
    query_instruction + query,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors="pt"
)

with torch.no_grad():

    query_output = model(**encoded_query)

    query_embedding = query_output.last_hidden_state[:, 0, :]

query_embedding = F.normalize(
    query_embedding,
    p=2,
    dim=1
)

print("\nQuery Embedding Shape:")
print(query_embedding.shape)

scores = query_embedding @ normalized_embeddings.T

print("\nQuery Similarity Scores:")
print(scores)

print("Scores Shape:", scores.shape)

TOP_K = 2

top_scores, top_indices = torch.topk(
    scores,
    k=TOP_K,
    dim=1
)

print("\nTop Scores:", top_scores)
print("Top Indices:", top_indices)

print("\nRetrieved Documents:")

for rank, (score, index) in enumerate(
    zip(top_scores[0], top_indices[0]),
    start=1
):

    print(f"\nRank: {rank}")
    print(f"Text: {texts[index.item()]}")
    print(f"Similarity: {score.item():.4f}")