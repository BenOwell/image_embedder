import gc
from tqdm import tqdm
import pickle
from datetime import datetime
import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt
from PIL import Image
import os
import random
from tqdm import tqdm
import pandas as pd
import tifffile
import imagecodecs

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from model import VAE

# Generate placeholder data
num_samples = 100
image_size = 128
images_cell_lines = [
    torch.randn(num_samples, 3, image_size, image_size),
    torch.randn(num_samples, 3, image_size, image_size)
]
cell_lines = ['cell_line_1', 'cell_line_2']

def train_autoencoder(model, dataloader, num_epochs=1, learning_rate=1e-3):
    # Set model to train mode
    model.train()
    # Define loss function and optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Move model to GPU if available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Train the model
    for epoch in range(num_epochs):
        # Loop over the data
        for data in tqdm(dataloader):
            # Get the inputs
            inputs = data.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward + backward + optimize
            recon_batch, mu, logvar = model(inputs)
            recon_loss = F.mse_loss(recon_batch, inputs, reduction='sum')
            kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kld_loss
            loss.backward()
            optimizer.step()

        # Print statistics
        print('Epoch [{}/{}], Loss: {:.4f}'.format(epoch+1, num_epochs, loss.item()))
    return model

models = []
for i in range(len(cell_lines)):
  # Define the model
  model = VAE()
  # Define the dataloader
  dataloader = torch.utils.data.DataLoader(images_cell_lines[i], batch_size=32, shuffle=True)
  # Train the model
  model = train_autoencoder(model, dataloader, num_epochs=10)
  # Save the model
  models.append(model)

def get_embedding(model, dataloader):
    # Set model to evaluation mode
    model.eval()
    # Move model to GPU if available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # Get the embeddings
    embeddings = []
    with torch.no_grad():
        for data in dataloader:
            inputs = data.to(device)
            # Get the output of the encoder
            mu, _ = model.encode(inputs)
            embeddings.append(mu)
    return torch.cat(embeddings, dim=0)

x_embed_list = []
for i in range(len(cell_lines)):
  dataloader = torch.utils.data.DataLoader(images_cell_lines[i], batch_size=32, shuffle=False)
  x_embed = get_embedding(models[i], dataloader)
  x_embed_list.append(x_embed)

for i in range(len(cell_lines)):
    np.save('embeddings_'+cell_lines[i]+'.npy', x_embed_list[i].detach().cpu().numpy())

plt.figure(figsize=(10, 10))
plt.rcParams['axes.prop_cycle'] = plt.cycler(color=plt.cm.Set1.colors)
for i in tqdm(range(len(cell_lines))):
  # Move the tensor to CPU before converting to NumPy
  plt.scatter(x_embed_list[i][:,0].detach().cpu().numpy(), x_embed_list[i][:,1].detach().cpu().numpy(), label=cell_lines[i], alpha=0.8, s=16,edgecolors='black', linewidths=0.1)

# Place the legend outside the plot to avoid overlap
legend = plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
for handle in legend.legend_handles:
    handle.set_alpha(1.0)
    handle.set_sizes([16])

# Adjust layout to prevent labels/elements from being cut off
plt.tight_layout()
plt.axis('equal')

save_path = 'cell_atlas_cluster_image_all_scopes.jpg'
plt.savefig(save_path, bbox_inches='tight', format='jpg')

# plt.show()
