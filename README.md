# Landslide Model Training

This repository demonstrates how to train a landslide detection model using data from the **Jølster landslides** and the **Hans extreme weather event**.

## Repository Structure

- **data/**  
  Contains GeoJSON files with polygons for the landslides.

- **tmp_data/**  
  Temporary folder (you need to create this) where downloaded satellite image tiles are stored.

- **download_training_data.ipynb**  
  Downloads training data from Google Earth Engine for Jølster and Hans.  
  The notebook saves satellite image tiles where the landslides are located.

- **create_training_data.ipynb**  
  Lets you select which tiles to use for training and which to reserve for testing.

- **training.ipynb**  
  Trains the landslide model on the selected dataset.

- **testing.ipynb**  
  Visualizes the model’s performance on unseen test tiles.

- **source.py**  
  Contains shared source code used by the notebooks.

- **investiagate_one_tile.ipynb**  
  Reproduces the results from the FoU project: NVE - Automatisk satelittdeteksjon jord-flomskred


## Setup

Before running any notebooks, create a Conda environment with Python 3.12:

```bash
conda create -n landslide python=3.12
conda activate landslide
```


### Install dependencies

All required packages are listed in requirements.txt.

It is recommended to install the packages **one by one using Conda**:


```bash
# Example:
 conda install <package-name> -c conda-forge
```

### GPU and CUDA requirements

- A GPU is required for training the model.
- Make sure you have a compatible NVIDIA GPU with the proper drivers installed.
- Install the **CUDA Toolkit** and **cuDNN** library versions compatible with your TensorFlow installation.
- You can verify GPU availability in Python with:

```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```


## Usage


You can then either follow the full workflow to train on all data from Hans and Jølster **or** run the example notebook to reproduce results from the project *"NVE – Automatisk satelittdeteksjon jord- og flomskred"*.


### Option 1 — Full workflow on all data from Hans and Jølster

1. Run `download_training_data.ipynb` to fetch satellite imagery.  
2. Use `create_training_data.ipynb` to prepare the training and testing datasets.  
3. Train the model with `training.ipynb` (**requires a GPU**).  
4. Evaluate and visualize the results in `testing.ipynb`.  

---

### Option 2 — Reproduce project results

To reproduce the results from the *NVE – Automatisk satelittdeteksjon jord- og flomskred* project, run:

       investigate_one_tile.ipynb (**requires a GPU**).  


## Requirements

- Python 3.12  
- Jupyter Notebook  
- Google Earth Engine Python API  
- A GPU with CUDA support (required for model training)  
- NVIDIA CUDA Toolkit and cuDNN (versions compatible with your TensorFlow installation)

