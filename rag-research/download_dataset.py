
from beir import util

dataset = "nq"
url = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    "thakur/BEIR/datasets/nq.zip"
)

data_path = util.download_and_unzip(
    url,
    "datasets"
)

print("Dataset downloaded successfully!")
print("Location:", data_path)
