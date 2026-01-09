from datasets import load_dataset, load_from_disk, DatasetDict
from transformers import AutoTokenizer

# Load train and test files separately to handle schema differences
train_dataset = load_dataset("json", data_files="/mnt/ceph_rbd/hfdatasets/eedi_context/train_eedi_custom_data.jsonl")["train"]
test_dataset = load_dataset("json", data_files="/mnt/ceph_rbd/hfdatasets/eedi_context/test_eedi_custom_data.jsonl")["train"]

EEDI_dataset = DatasetDict({
    "train":train_dataset,
    "test":test_dataset
})

eedi_train = EEDI_dataset["train"].train_test_split(train_size=0.9,seed=42)
eedi_train["validation"] = eedi_train.pop("test")
eedi_train["test"] = EEDI_dataset["test"]

eedi_train.save_to_disk('/mnt/ceph_rbd/hfdatasets/eedi_50')