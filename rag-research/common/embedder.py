import torch 
import torch.nn.functional as F
from transformers import AutoModel,AutoTokenizer

class Embedder:
    def __init__(self,model_name="BAAI/bge-small-en-v1.5",device=None) -> None:

        if device == None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.device = device
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    def _encode(self,texts):

        encoded_input = self.tokenizer(
            texts,
            padding=True,
            max_length=512,
            return_tensors="pt",
            truncation=True
        )

        encoded_input = encoded_input.to(self.device)

        with torch.inference_mode():
            outputs = self.model(**encoded_input)
            embeddings = outputs.last_hidden_state[:,0,:]
            embeddings = F.normalize(
                embeddings,
                p=2,
                dim=1
            )

            return embeddings.cpu()
        
    def embed_documents(self, texts):
        return self._encode(texts)

    def embed_queries(self, queries):

        instruction = (
            "Represent this sentence for searching "
            "relevant passages: "
        )

        instructed_queries = [
            instruction + query
            for query in queries
        ]

        return self._encode(instructed_queries)