import torch
from common.embedder import Embedder

embedder = Embedder()

texts = [
    "Dogs are loyal animals.",
    "Puppies are affectionate pets.",
    "Python is a programming language."
]

queries = [
    "Which animals are good pets?"
]

document_embeddings = embedder.embed_documents(texts)

query_embeddings = embedder.embed_queries(queries)

print("Model Device:", embedder.device)

print("Document Embeddings Shape:",
      document_embeddings.shape)

print("Query Embeddings Shape:",
      query_embeddings.shape)

print("Embedding Device:",
      document_embeddings.device)

print("Embedding Norms:",
      torch.norm(document_embeddings, dim=1))

scores = query_embeddings @ document_embeddings.T

print("Similarity Scores:", scores)

top_scores, top_indices = torch.topk(
    scores,
    k=2,
    dim=1
)

for rank, (score, index) in enumerate(
    zip(top_scores[0], top_indices[0]),
    start=1
):

    print(f"\nRank: {rank}")
    print(f"Text: {texts[index.item()]}")
    print(f"Similarity: {score.item():.4f}")