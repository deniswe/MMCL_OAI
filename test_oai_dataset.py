from torch.utils.data import DataLoader
from datasets.oai_tiny_dataset import OAITinyDataset

csv_path = "/vol/miltank/users/wden/ContLearn/MMCL-Tabular-Imaging/tiny_oai_multimodal_5patients.csv"

ds = OAITinyDataset(csv_path)
loader = DataLoader(ds, batch_size=2, shuffle=True)

batch = next(iter(loader))

print("image:", batch["image"].shape)
print("tabular:", batch["tabular"].shape)
print("label:", batch["label"])
print("id:", batch["id"])
print("side:", batch["side"])