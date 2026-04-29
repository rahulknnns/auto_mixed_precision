from torch.utils.data import Dataset
import os
import numpy as np

class AMPDataset(Dataset):
    def __init__(self, data_dir,list_path):
        self.data_dir = data_dir
        with open(list_path,'r') as f:
            input_files = f.readlines()
        input_files = [f.strip() for f in input_files]
        self.data_list = input_files

    def __len__(self):
        return len(self.data_list)
        

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir,self.data_list[idx] + ".npz")
        data = np.load(file_path)
        return dict(data)