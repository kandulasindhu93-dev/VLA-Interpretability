"""Talk2Car command-grounded image sequences using a prepared JSONL manifest."""
from .manifest_dataset import ManifestDrivingDataset
from .base_dataset import ActionMapping

class Talk2CarDataset(ManifestDrivingDataset):
    dataset_name = "Talk2Car"
    action_mapping = ActionMapping(notes="Talk2Car provides language grounding; control fields are optional and are not inferred from commands.")
