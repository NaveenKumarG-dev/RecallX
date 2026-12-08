import torch 
import torch.functional as f
from transformers import AutoModel,AutoTokenizer

class Embedder:
    def __init__(self,model_name="BAAI/bge-small-en-v1.5") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model = self.model.to(self.device)
        self.model.eval()

    