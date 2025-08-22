import torch
import argparse
from monai.networks.nets import SwinUNETR
from monai.transforms import Activations, AsDiscrete
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from monai.utils.enums import MetricReduction
import dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from utils import train, val, save_checkpoint
import numpy as np
from tqdm import tqdm
import time


parser = argparse.ArgumentParser(description="training hyperparameters")
parser.add_argument("--DATASET_PATH", type=str, default="vietanh21/brats-2021-task-1-dataset", help="path to the dataset in Kaggle")
parser.add_argument("--epochs", type=int, default=200, help="number of training epochs")
parser.add_argument("--TARGET_DIR", type=str, default=".", help="path to store the dataset")
parser.add_argument("--lr", type=float, default=1e-4, help="optimizer's learning rate")
parser.add_argument("--weight_decay", type=float, default=1e-5, help="optimizer's weight decay hyperparameter")
parser.add_argument("--checkpoint_dir", type=str, default=".", help="directory to save the checkpoint")

args = parser.parse_args()

brats_dataset = dataset.BraTSDataset(dataset_path=args.DATASET_PATH, target_dir=args.TARGET_DIR)
brats_dataset.download_from_kaggle()
train_data, val_data = brats_dataset.dataset_handeling()
train_loader, val_loader = dataset.get_loaders(train_data, val_data)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SwinUNETR( in_channels=4, 
                  out_channels=3, 
                  feature_size=48, 
                  use_checkpoint=True).to(device)
epochs = args.epochs
loss_func = DiceLoss(sigmoid=True, to_onehot_y=False)
optimizer = AdamW(params=model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
active_func = Activations(sigmoid=True)
threshold = AsDiscrete(argmax=False, threshold=0.5)
dice_acc = DiceMetric(include_background=True, reduction=MetricReduction.MEAN_BATCH, get_not_nans=True)
scheduler = CosineAnnealingLR(optimizer, T_max=epochs)


def trainer(
  model,
  device, 
  train_loader, 
  val_loader, 
  loss_fn, 
  acc_fn,
  optimizer,
  scheduler, 
  active_func, 
  threshold, 
  epochs
):
  val_acc_max = 0.0
  dices_tc = []
  dices_wt = []
  dices_et = []
  dices_avg = []
  loss_epochs = []
  trains_epoch = []
  for epoch in tqdm(range(epochs)):
          
    print(time.ctime(), "Epoch:", epoch+1)
    epoch_time = time.time()
        
    train_loss = train(
        model,
        device,
        train_loader,
        optimizer,
        loss_fn,
    )
    print(f"Epoch: {epoch+1}/{epochs} | Loss: {train_loss:.4f} | time: {(time.time() - epoch_time) / 60:.3f} minutes")
  
    if (epoch + 1) % 10 == 0:
      loss_epochs.append(train_loss)
      trains_epoch.append(epoch)
      epoch_time = time.time()
      val_acc = val(
          model,
          device,
          val_loader,
          epoch=epoch,
          acc_fn=acc_fn,
          active_func=active_func,
          threshold=threshold, 
      )
      dice_tc = val_acc[0]
      dice_wt = val_acc[1]
      dice_et = val_acc[2]
      val_avg_acc = np.mean(val_acc)
      print(f"Final validation stats {epoch+1}/{epochs} | dice_tc: {dice_tc:.4f} | dice_wt: {dice_wt:.4f} | dice_et: {dice_et:.4f}")
      print(f"Average dice similarity: {val_avg_acc:.4f}")
      print(f"Time: {(time.time() - epoch_time) / 60:.3f} minutes")
          
      dices_tc.append(dice_tc)
      dices_wt.append(dice_wt)
      dices_et.append(dice_et)
      dices_avg.append(val_avg_acc)
      if val_avg_acc > val_acc_max:
        print(f"new best accuracy({val_acc_max:.4f} --> {val_avg_acc:.4f}). ")
        val_acc_max = val_avg_acc
        save_checkpoint(
          model=model,
          epoch=epoch,
          best_val_acc=val_acc_max,
          checkpoint_dir=args.checkpoint_dir
        )
      scheduler.step()
  
  print("Training Finished !, Best Accuracy: ", val_acc_max)
  return (
      val_acc_max,
      dices_tc,
      dices_wt,
      dices_et,
      dices_avg,
      loss_epochs,
      trains_epoch,
  )

(
  val_acc_max,
  dices_tc,
  dices_wt,
  dices_et,
  dices_avg,
  loss_epochs,
  trains_epoch,
) = trainer(
  model=model, 
  device=device,
  train_loader=train_loader, 
  val_loader=val_loader, 
  loss_fn=loss_func, 
  acc_fn=dice_acc, 
  optimizer=optimizer,
  scheduler=scheduler, 
  active_func=active_func, 
  threshold=threshold, 
  epochs=epochs,
)

print(f"training completed, best average dice: {val_acc_max:.4f} ")
