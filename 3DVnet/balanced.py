import numpy as np
import torch
from torch.utils.data import Sampler

class BalancedBatchSampler(Sampler):
    def __init__(self, original_dataset, subset_dataset):
        super(BalancedBatchSampler, self).__init__(data_source=subset_dataset)

        self.original_dataset = original_dataset
        self.subset_dataset = subset_dataset
        self.indices = subset_dataset.indices
        
        # Assuming the dataset has a "get_label" method to fetch the label of a sample
        self.labels = [self.original_dataset.get_label(i) for i in self.indices]
        
        # Fetching unique labels dynamically
        self.unique_labels = list(set(self.labels))
        
        # Split indices by class and store them in sets for efficient removal
        self.label_to_indices = {label: set(np.where(np.array(self.labels) == label)[0]) for label in self.unique_labels}

    def __iter__(self):
        # Balancing on the fly
        smallest_class_count = min(len(self.label_to_indices[label]) for label in self.unique_labels)
        for _ in range(smallest_class_count):
            batch = []
            for label in self.unique_labels:
                label_index = np.random.choice(list(self.label_to_indices[label]))
                batch.append(label_index)
                self.label_to_indices[label].remove(label_index)
            np.random.shuffle(batch)
            yield batch

    def __len__(self):
        return min(len(self.label_to_indices[label]) for label in self.unique_labels)
