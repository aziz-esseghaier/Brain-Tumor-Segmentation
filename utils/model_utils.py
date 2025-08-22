import os
import torch
import numpy as np
from monai.inferers import sliding_window_inference
from monai.data import decollate_batch

def train(model,
          device, 
          loader, 
          optimizer, 
          loss_fn):
    
    epoch_loss_values = list()
    model.train()
  
    avg_loss = 0
    for i, batch in enumerate(loader):
        img, label = batch["image"].to(device), batch["label"].to(device)
        optimizer.zero_grad()
        output = model(img)
        loss = loss_fn(output, label)
        loss.backward()
        optimizer.step()
        avg_loss+=loss.item()
      
    avg_loss /= len(loader)
  
    return avg_loss


def val(model, 
        device,
        loader, 
        acc_fn,
        active_func,
        threshold,
        epoch):

    model.eval()
    sum_values = 0
    count_values = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            img, target = batch['image'].to(device), batch['label'].to(device)
            logits = sliding_window_inference(inputs=img,
                                            roi_size=[128, 128, 128], 
                                            sw_batch_size=2, 
                                            predictor=model, 
                                            overlap=0.5)

            val_labels_list = decollate_batch(target)
            val_output_list = decollate_batch(logits)
            val_output_convert = [threshold(active_func(val_tensor)) for val_tensor in val_output_list]
            acc_fn.reset()
            acc_fn(y_pred=val_output_convert, y=val_labels_list)
            scores, not_nans = acc_fn.aggregate()
            sum_values += scores.cpu().numpy() * not_nans.cpu().numpy()
            count_values += not_nans.cpu().numpy()
            acc_avg = np.where(count_values>0, sum_values / count_values, sum_values)

            dice_tc = acc_avg[0]
            dice_wt = acc_avg[1]
            dice_et = acc_avg[2]
          
    return acc_avg

def save_checkpoint(model, epoch, best_acc, checkpoint_dir, filename="checkpoint.pt"):
    model_state_dict = model.state_dict()
    checkpoint = {"epoch": epoch+1, "state_dict": model_state_dict, "best_accuracy": best_acc}
    final_dir = os.path.join(checkpoint_dir, filename)
    torch.save(checkpoint, final_dir)
    print(f"checkpoint has been saved in {final_dir}")
