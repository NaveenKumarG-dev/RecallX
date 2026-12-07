import numpy as np

token_embeddings = np.array([
    [0.3, 0.6],
    [0.6, 0.3],
    [0.9, 0.9],
    [0.4, 0.8],
    [0.2, 0.5]
])

attention_mask = np.array([1, 1, 1, 0, 0])

expanded_mask = attention_mask[:, None]

masked_embeddings = token_embeddings * expanded_mask

sentence_embedding = (
    masked_embeddings.sum(axis=0)
    / attention_mask.sum()
)

print("Token Embeddings Shape:", token_embeddings.shape)
print("Attention Mask Shape:", attention_mask.shape)
print("Expanded Mask Shape:", expanded_mask.shape)

print("\nMasked Embeddings:")
print(masked_embeddings)

print("\nSentence Embedding:", sentence_embedding)
print("Embedding Shape:", sentence_embedding.shape)