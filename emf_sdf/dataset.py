# --------------------------------------------------------
# Network and data pipeline adapted from
# Functional Diffusion: https://github.com/1zb/functional-diffusion (MIT License)
# 3DShape2VecSet:       https://github.com/1zb/3DShape2VecSet (MIT License)
# --------------------------------------------------------
import os
import glob
import random
from torch.utils.data import DataLoader

import torch
from torch.utils import data

import numpy as np

from PIL import Image

import h5py

category_ids = {
    '02691156': 0,
    '02747177': 1,
    '02773838': 2,
    '02801938': 3,
    '02808440': 4,
    '02818832': 5,
    '02828884': 6,
    '02843684': 7,
    '02871439': 8,
    '02876657': 9, 
    '02880940': 10,
    '02924116': 11,
    '02933112': 12,
    '02942699': 13,
    '02946921': 14,
    '02954340': 15,
    '02958343': 16,
    '02992529': 17,
    '03001627': 18,
    '03046257': 19,
    '03085013': 20,
    '03207941': 21,
    '03211117': 22,
    '03261776': 23,
    '03325088': 24,
    '03337140': 25,
    '03467517': 26,
    '03513137': 27,
    '03593526': 28,
    '03624134': 29,
    '03636649': 30,
    '03642806': 31,
    '03691459': 32,
    '03710193': 33,
    '03759954': 34,
    '03761084': 35,
    '03790512': 36,
    '03797390': 37,
    '03928116': 38,
    '03938244': 39,
    '03948459': 40,
    '03991062': 41,
    '04004475': 42,
    '04074963': 43,
    '04090263': 44,
    '04099429': 45,
    '04225987': 46,
    '04256520': 47,
    '04330267': 48,
    '04379243': 49,
    '04401088': 50,
    '04460130': 51,
    '04468005': 52,
    '04530566': 53,
    '04554684': 54,
}

class ShapeNet_Without_H5(data.Dataset):
    def __init__(
            self, dataset_folder,real_dataset_folder,bad_log_path, split, 
            categories=None, transform=None, sampling=True, 
            num_samples=4096, return_surface=True, surface_sampling=True, 
            pc_size=2048, replica=16
        ):
        
        self.pc_size = pc_size

        self.transform = transform
        self.num_samples = num_samples
        self.sampling = sampling
        self.split = split

        self.dataset_folder = dataset_folder
        self.return_surface = return_surface
        self.surface_sampling = surface_sampling

        self.real_dataset_folder = real_dataset_folder

        self.dataset_folder = dataset_folder
        self.point_folder = os.path.join(self.dataset_folder, 'ShapeNetV2_point')
        self.real_categories = []
        if categories is None:
            categories = os.listdir(self.point_folder)
            categories = [c for c in categories if os.path.isdir(os.path.join(self.point_folder, c)) and c.startswith('0')]
        categories.sort()
        

        self.models = []

        with open(bad_log_path, "w") as logf:
            for c_idx, c in enumerate(categories):
                subpath = os.path.join(self.point_folder, c)
                assert os.path.isdir(subpath)
                
                categories_path = os.path.join(self.real_dataset_folder, c)
                if os.path.exists(categories_path):
                    self.real_categories.append(category_ids[c])
                else:
                    continue
                split_file = os.path.join(subpath.replace('ShapeNetV2_sdf', 'ShapeNetV2_point'), split + '.lst')
                with open(split_file, 'r') as f:
                    models_c = f.read().split('\n')
            
                for m in models_c:
                    if m.strip() == "":
                        continue
                    npz_path = os.path.join(self.real_dataset_folder, c, m)
                    if not npz_path.endswith(".npz"):
                        npz_path += ".npz"

                    if os.path.exists(npz_path):
                        self.models.append({'category': c, 'model': m.replace('.npz', '')})
                    else:
                        logf.write(f"Missing: {npz_path}\n")

        self.replica = replica

    def all_category(self):
        return self.real_categories
    def __getitem__(self, idx):
        idx = idx % len(self.models)

        category = self.models[idx]['category']

        model = self.models[idx]['model']

        npz_path = os.path.join(self.real_dataset_folder, category, model + ".npz")
        data = np.load(npz_path)

        vol_points = data['vol_points']
        vol_sdf = data['vol_sdf']
        near_points = data['near_points']
        near_label = data['near_sdf']
        surface = data['surface_points']

        if self.return_surface:
            if self.surface_sampling:
                ind = np.random.default_rng().choice(surface.shape[0], self.pc_size, replace=False)
                surface = surface[ind]
            surface = torch.from_numpy(surface)

        ind = np.random.default_rng().choice(vol_points.shape[0], self.num_samples, replace=False)
        vol_points2 = vol_points[ind]
        vol_sdf2 = vol_sdf[ind]
            
        if self.sampling:
            
            ind = np.random.default_rng().choice(vol_points.shape[0], 1024, replace=False)
            vol_points = vol_points[ind]
            vol_sdf = vol_sdf[ind]

            
            ind = np.random.default_rng().choice(near_points.shape[0], 1024, replace=False)
            near_points = near_points[ind]
            near_label = near_label[ind]

        
        vol_points = torch.from_numpy(vol_points)
        vol_sdf = torch.from_numpy(vol_sdf).float()

        vol_points2 = torch.from_numpy(vol_points2)
        vol_sdf2 = torch.from_numpy(vol_sdf2).float()
        
        if self.split == 'train':
            near_points = torch.from_numpy(near_points)
            near_label = torch.from_numpy(near_label).float()

        
            points = torch.cat([vol_points, near_points], dim=0)
            labels = torch.cat([vol_sdf, near_label], dim=0)
        else:

            near_points = torch.from_numpy(near_points)
            near_label = torch.from_numpy(near_label).float()

        
            points = torch.cat([vol_points, near_points], dim=0)
            labels = torch.cat([vol_sdf, near_label], dim=0)

        if self.transform:
            surface, points = self.transform(surface, points)

        if self.return_surface:
            return points, labels, vol_points2, vol_sdf2, surface, category_ids[category]#,f"{category}_{model}"
        else:
            return points, labels, category_ids[category],f"{category}_{model}"

    def __len__(self):
        if self.split != 'train':
            return len(self.models)
        else:
            return len(self.models) * self.replica

def build_shape_surface_occupancy_dataset(split, data_path, real_data_path, bad_log_path):
    """`data_path/ShapeNetV2_point/<category>/{train,val,test}.lst` hold the splits,
    `real_data_path/<category>/<model>.npz` the SDF samples of each shape."""
    if split == 'train':
        return ShapeNet_Without_H5(
            data_path, real_data_path, bad_log_path,
            split=split, transform=None, sampling=True,
            num_samples=1024*48, return_surface=True, surface_sampling=True,
            pc_size=1024*8
        )
    return ShapeNet_Without_H5(
        data_path, real_data_path, bad_log_path,
        split=split, transform=None, sampling=True,
        num_samples=1024*48, return_surface=True, surface_sampling=True,
        pc_size=50000
    )
