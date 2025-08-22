import os
import torch
import gradio as gr
import argparse
import numpy as np
import nibabel as nib
from monai.networks.nets import SwinUNETR
from monai.transforms import (Compose,
                              NormalizeIntensityd,
                              ResizeWithPadOrCropd,
                              ToTensord)
from utils import get_overlay_figure




parser = argparse.ArgumentParser(description="parser for the weights' path")
parser.add_argument("model_path", type=str, help="path to the model's weights")
args = parser.parse_args()

cached_images = []
cached_masks = []

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SwinUNETR(in_channels=4, 
                  out_channels=3, 
                  feature_size=48, 
                  use_checkpoint=True).to(device)
model.load_state_dict(torch.load(args.model_path))

"""Prediction function that stores the processed image and mask for slider use"""
def predict_and_store(flair_file, t1_file, t1ce_file, t2_file):
  global cached_images, cached_masks
  global model, device

  val_transform = Compose([
  NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
  ResizeWithPadOrCropd(keys="image", spatial_size=(128, 128, 128)),
  ToTensord(keys="image")
  ])

  flair = nib.load(flair_file.name).get_fdata()
  t1 = nib.load(t1_file.name).get_fdata()
  t1ce = nib.load(t1ce_file.name).get_fdata()
  t2 = nib.load(t2_file.name).get_fdata()

  image = np.stack([flair, t1, t1ce, t2], axis=0)
  data = {"image": image}
  data = val_transform(data)
  image_tensor = data["image"].unsqueeze(0).to(device)

  model.eval()
  with torch.no_grad():
    output = model(image_tensor)
    prob = torch.sigmoid(output)
    seg = prob[0].detach().cpu().numpy()
    seg = (seg > 0.5).astype(np.int8)
    seg_out = np.zeros((seg.shape[1], seg.shape[2], seg.shape[3]))
    seg_out[seg[1] == 1] = 2
    seg_out[seg[0] == 1] = 1
    seg_out[seg[2] == 1] = 4
  
  cached_images = image_tensor.cpu().numpy()[0, 0]
  cached_masks = seg_out
  return f"Segmentation done. Use the slider to browse slices."

"""Function to get the overlay for a specific slice"""
def get_slice_overlay(slice_index):
  global cached_images, cached_masks
  if len(cached_images) == 0:
      return None
  return get_overlay_figure(cached_images, cached_masks, slice_index)



""" Gradio interface"""
with gr.Blocks() as iface:
  gr.Markdown("### SwinUNETR Segmentation Viewer with Slider")
  
  with gr.Row():
    flair = gr.File(file_types=[".nii", ".nii.gz"], label="FLAIR (.nii.gz)")
    t1 = gr.File(file_types=[".nii", ".nii.gz"], label="T1 (.nii.gz)")
    t1ce = gr.File(file_types=[".nii", ".nii.gz"], label="T1ce (.nii.gz)")
    t2 = gr.File(file_types=[".nii", ".nii.gz"], label="T2 (.nii.gz)")
  
  output_msg = gr.Textbox(label="Status")
  run_button = gr.Button("Run Segmentation")
  
  run_button.click(fn=predict_and_store,
                   inputs=[flair, t1, t1ce, t2],
                   outputs=output_msg)
  
  gr.Markdown("### View Slices with Overlay")
  slice_slider = gr.Slider(minimum=0, maximum=127, value=64, step=1, label="Slice Index")
  slice_image = gr.Image(type="pil", label="Segmentation Overlay")
  
  slice_slider.change(fn=get_slice_overlay,
                      inputs=slice_slider,
                      outputs=slice_image)

iface.launch(debug=True)
