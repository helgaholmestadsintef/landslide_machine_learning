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

## Usage

1. Clone this repository and create a folder called `tmp_data/`.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
3. Run `download_training_data.ipynb` to fetch satellite imagery.  
4. Use `create_training_data.ipynb` to prepare the training and testing datasets.  
5. Train the model with `training.ipynb` (**requires a GPU**).  
6. Evaluate and visualize the results in `testing.ipynb`.  

## Requirements

- Python 3.x  
- Jupyter Notebook  
- Google Earth Engine Python API  
- A GPU is required for training the model  
