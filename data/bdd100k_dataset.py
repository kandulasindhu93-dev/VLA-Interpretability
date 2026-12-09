"""BDD100K video-frame sequences using a prepared JSONL manifest."""
from .manifest_dataset import ManifestDrivingDataset
from .base_dataset import ActionMapping

class BDD100KDataset(ManifestDrivingDataset):
    dataset_name = "BDD100K"
    action_mapping = ActionMapping(notes="BDD100K perception labels are not direct controls. Populate action fields only with an explicit, documented mapping.")
