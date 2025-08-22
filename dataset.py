import os
import torch
import argparse
from glob import glob
from kaggle.api.kaggle_api_extended import KaggleApi
from monai.data import Dataset, DataLoader
from monai.transforms import (Compose, 
                              LoadImaged,
                              ConvertToMultiChannelBasedOnBratsClassesd, 
                              CropForegroundd, 
                              RandCropByLabelClassesd,
                              RandFlipd, 
                              NormalizeIntensityd, 
                              RandScaleIntensityd, 
                              RandShiftIntensityd, 
                              RandGaussianNoised,
                              RandGaussianSmoothd,
                              RandAdjustContrastd,
                              ToTensord)



parser = argparse.ArgumentParser(description="number of training and validation images")
parser.add_argument("--num_train_imgs", type=int, default=500, help="number of training images")
parser.add_argument("--num_val_imgs", type=int, default=100, help="number of validation images")
args = parser.parse_args()


class BraTSDataset():
    def __init__(self, dataset_path, target_dir):
        self.path = dataset_path
        self.target_dir = target_dir

    
    def download_from_kaggle(self):
        """
        This function downloads the BraTS2021 dataset from kaggle using the kaggle api.
        
        To create your kaggle api token visit this url: https://www.kaggle.com/settings
        and scroll to the API section.
        
        Make sure to put the obtained kaggle.json file in ~/.kaggle/kaggle.json if using Linux or Mac
        or in C:\Users\<YourUserName>\.kaggle\kaggle.json if using Windows.
        """

        
        api = KaggleApi()
        api.authenticate()
        api.dataset_download_files(self.path, path=self.target_dir, unzip=True)
    
    # a function that checks if a directory has 5 subfiles
    def has_five_subfiles(self, dir_path):
        count = sum(1 for entry in os.scandir(dir_path) if entry.is_file())
        return count == 5

    def get_data(self, list1):

        """
         this function splits the MRI dataset into training and validation sets.
         from the provided list of patient directories (list1), it selects:
           - 300 training cases and 100 validation cases
           - Each case includes 4 MRI modalities (_flair, _t1, _t1ce, _t2)
           - Segmentation labels (_seg or _seg_new)
         it ensures no patient overlap between training, validation, and fold1_imgs.
         the returned output is 10 lists: train and validation file paths for each modality and labels.
        """
  
        num_train_imgs = args.num_train_imgs
        num_val_imgs = args.num_val_imgs
        
        train_flair, train_t1, train_t1ce, train_t2, train_labels = list(), list(), list(), list(), list()
        val_flair, val_t1, val_t1ce, val_t2, val_labels = list(), list(), list(), list(), list()
        check_list = list()
        count = 0
  
        for path in list1:
            if count >= num_train_imgs:
                break
            else:
                img_name = path.split(os.sep)[-1]
                check_list.append(img_name)
                train_flair.append(glob(os.path.join(path, "*_flair.nii"))[0])
                train_t1.append(glob(os.path.join(path, "*_t1.nii"))[0])
                train_t1ce.append(glob(os.path.join(path, "*_t1ce.nii"))[0])
                train_t2.append(glob(os.path.join(path, "*_t2.nii"))[0])
                seg_1 = glob(os.path.join(path, "*_seg.nii"))
                seg_2 = glob(os.path.join(path, "*_seg_new.nii"))
                if len(seg_1) != 0:
                    train_labels.append(seg_1[0])
                else:
                    train_labels.append(seg_2[0])
                count += 1
        
        count = 0
  
        for path in list1:
            if count >= num_val_imgs:
                break
            else:
                img_name = path.split(os.sep)[-1]
                if img_name not in check_list:
                    val_flair.append(glob(os.path.join(path, "*_flair.nii"))[0])
                    val_t1.append(glob(os.path.join(path, "*_t1.nii"))[0])
                    val_t1ce.append(glob(os.path.join(path, "*_t1ce.nii"))[0])
                    val_t2.append(glob(os.path.join(path, "*_t2.nii"))[0])
                    seg_1 = glob(os.path.join(path, "*_seg.nii"))
                    seg_2 = glob(os.path.join(path, "*_seg_new.nii"))
                    if len(seg_1) != 0:
                        val_labels.append(seg_1[0])
                    else:
                        val_labels.append(seg_2[0])
                    count += 1
  
  
        return (train_flair, 
                train_t1, 
                train_t1ce, 
                train_t2, 
                train_labels, 
                val_flair, 
                val_t1, 
                val_t1ce, 
                val_t2, 
                val_labels)


    def dataset_handeling(self):
        data_dir = os.path.join(self.target_dir, "brats-2021-task-1-dataset")
        paths = sorted(glob(os.path.join(data_dir, "*")))
        five_subfiles = list()
        for path in paths:
            if self.has_five_subfiles(path):
                five_subfiles.append(path) 
                
        #split the data into training and validation images
        (
          train_flair, 
          train_t1, 
          train_t1ce, 
          train_t2, 
          train_labels, 
          val_flair, 
          val_t1, 
          val_t1ce, 
          val_t2, 
          val_labels
        ) = self.get_data(five_subfiles)
  
        train_data, val_data = list(), list()    #a list of dictionaries containing the training images and their labels (not yet in tensor form) 
  
        for i in range(len(train_flair)):
            d1 = {
                "image": [train_flair[i], 
                train_t1[i], 
                train_t1ce[i], 
                train_t2[i]],
                "label": train_labels[i]
            }
            train_data.append(d1)
        for i in range(len(val_flair)):
            d2 = {
                "image": [val_flair[i], 
                val_t1[i], 
                val_t1ce[i], 
                val_t2[i]],
                "label": val_labels[i]
            }
            val_data.append(d2)

        return train_data, val_data


def get_loaders(train_data, val_data):
    
    train_transform = Compose(
    [
      LoadImaged(keys=["image", "label"]),
      ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
      CropForegroundd(
                  keys=["image", "label"],
                  source_key="image",
                  k_divisible=[128, 128, 128],
              ),
      RandCropByLabelClassesd(
      keys=["image", "label"],
      label_key="label",
      spatial_size=[128, 128, 128],
      num_classes=4,
      ratios=[0.3, 0.3, 0.2],
      num_samples=1),
    
      RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
      RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
      RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
    
      RandGaussianNoised(keys="image", prob=0.15, mean=0.0, std=0.1),
      RandGaussianSmoothd(keys="image", prob=0.15, sigma_x=(0.5, 1.5)),
      RandAdjustContrastd(keys="image", prob=0.15, gamma=(0.7, 1.3)),
    
      NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
      RandScaleIntensityd(keys="image", factors=0.1, prob=1.0),
      RandShiftIntensityd(keys="image", offsets=0.1, prob=1.0),
      ToTensord(keys=["image", "label"])
    ]
    )
    val_transform = Compose(
    [
      LoadImaged(keys=["image", "label"]), 
      ConvertToMultiChannelBasedOnBratsClassesd(keys="label"),
      NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
      ToTensord(keys=["image", "label"])
    ]
    )
    
    train_dataset = Dataset(data=train_data, transform=train_transform)
    train_loader = DataLoader(dataset=train_dataset, batch_size=1, shuffle=True)
    
    val_dataset = Dataset(data=val_data, transform=val_transform)
    val_loader = DataLoader(dataset=val_dataset, batch_size=1)
    
    return train_loader, val_loader
