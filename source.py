import tensorflow as tf
import math
import os
import ee
import rasterio
import requests
import numpy as np
import json
import geopandas as gpd
from shapely.geometry import Polygon,MultiPolygon
from matplotlib.patches import Polygon as PolygonPatch

def rotate_tensor(image, angle_rad, interpolation='BILINEAR', fill_value=0.0):
    """
    Rotate a 3D image tensor (H, W, C) by angle_rad radians.
    interpolation: 'BILINEAR' or 'NEAREST'
    fill_value: value for empty areas after rotation
    """
    angle_rad = tf.cast(angle_rad, tf.float32)

    # Get image center
    h = tf.cast(tf.shape(image)[0], tf.float32)
    w = tf.cast(tf.shape(image)[1], tf.float32)
    cx = w / 2.0
    cy = h / 2.0

    # Rotation matrix
    cos_a = tf.math.cos(angle_rad)
    sin_a = tf.math.sin(angle_rad)

    # Translate to center, rotate, translate back
    x_offset = cx - cos_a * cx + sin_a * cy
    y_offset = cy - sin_a * cx - cos_a * cy

    transform = [cos_a, -sin_a, x_offset,
                 sin_a,  cos_a, y_offset,
                 0.0, 0.0]
    transform = tf.convert_to_tensor([transform], dtype=tf.float32)

    # Apply transformation
    rotated = tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.expand_dims(image, axis=0),
        transforms=transform,
        output_shape=tf.shape(image)[:2],
        interpolation=interpolation,
        fill_value=tf.cast(fill_value, tf.float32)  # NEW: fill value
    )
    return tf.squeeze(rotated, axis=0)


def rotate_image_and_mask(image, mask, angle_deg):
    angle_rad = tf.cast(angle_deg * math.pi / 180.0, tf.float32)  # ensure float32
    """Rotate image with bilinear interpolation, mask with nearest neighbor."""
    image_rot = rotate_tensor(image, angle_rad, interpolation='BILINEAR')
    mask_rot  = rotate_tensor(mask,  angle_rad, interpolation='NEAREST')
    return image_rot, mask_rot




def save_epoch(epoch,epoch_file):
    with open(epoch_file, "w") as f:
        f.write(str(epoch))

def load_epoch(epoch_file):
    if os.path.exists(epoch_file):
        with open(epoch_file, "r") as f:
            return int(f.read())
    return 0  # start fresh






def build_unet(input_shape):
    inputs = tf.keras.layers.Input(input_shape)

    # Encoder
    c1 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(inputs)
    c1 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(c1)
    p1 = tf.keras.layers.MaxPooling2D()(c1)

    c2 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(p1)
    c2 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(c2)
    p2 = tf.keras.layers.MaxPooling2D()(c2)

    # Bottleneck
    b1 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(p2)
    b1 = tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same')(b1)

    # Decoder
    u1 = tf.keras.layers.UpSampling2D()(b1)
    u1 = tf.keras.layers.Concatenate()([u1, c2])
    c3 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(u1)
    c3 = tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same')(c3)

    u2 = tf.keras.layers.UpSampling2D()(c3)
    u2 = tf.keras.layers.Concatenate()([u2, c1])
    c4 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(u2)
    c4 = tf.keras.layers.Conv2D(16, 3, activation='relu', padding='same')(c4)

    outputs = tf.keras.layers.Conv2D(1, 1, activation='sigmoid')(c4)

    model = tf.keras.Model(inputs, outputs)
    return model



# Get Sentinel-1 data
def get_s1_data(start_date, end_date, region, pass_direction):
    return ee.ImageCollection('COPERNICUS/S1_GRD') \
        .filterBounds(region) \
        .filterMetadata('transmitterReceiverPolarisation', 'equals', ["VV", "VH"]) \
        .filterMetadata('orbitProperties_pass', 'equals', pass_direction) \
        .filterMetadata('instrumentMode', 'equals', 'IW') \
        .filterDate(start_date, end_date)





def slope_correction(collection, region,options=None):
    # Set DEM
    dtm_col = ee.ImageCollection("users/vegar/dtm1/dtmcoll")
    DTM = ee.Image(dtm_col.mean())
    renderScale = 2
    DEM = DTM.reproject(crs='EPSG:4326', scale=2).clip(region).rename('elevation')

    if options is None:
        options = {}
    model = options.get('model', 'volume')
    print(model)
    elevation = options.get('elevation', DEM)
    buffer = options.get('buffer', 0)

    ninetyRad = ee.Image.constant(90).multiply(3.141592653589793 / 180)

    def _volume_model(theta_iRad, alpha_rRad):
        nominator = (ninetyRad.subtract(theta_iRad).add(alpha_rRad)).tan()
        denominator = (ninetyRad.subtract(theta_iRad)).tan()
        return nominator.divide(denominator)

    def _surface_model(theta_iRad, alpha_rRad, alpha_azRad):
        nominator = (ninetyRad.subtract(theta_iRad)).cos()
        denominator = alpha_azRad.cos().multiply((ninetyRad.subtract(theta_iRad).add(alpha_rRad)).cos())
        return nominator.divide(denominator)

    def _erode(img, distance):
        d = (img.Not().unmask(1)
             .fastDistanceTransform(30).sqrt()
             .multiply(ee.Image.pixelArea().sqrt()))
        return img.updateMask(d.gt(distance))

    def _masking(alpha_rRad, theta_iRad, proj, buffer):
        layover = alpha_rRad.lt(theta_iRad).rename('layover')
        shadow = alpha_rRad.gt(ee.Image.constant(-1).multiply(ninetyRad.subtract(theta_iRad))).rename('shadow')
        mask = layover.And(shadow)
        if buffer > 0:
            mask = _erode(mask, buffer)
        return mask.rename('no_data_mask')

    def _correct(image):
        geom = image.geometry()
        proj = image.select(1).projection()
        heading = ee.Terrain.aspect(image.select('angle')).reduceRegion(ee.Reducer.mean(), geom, 1000).get('aspect')
        sigma0Pow = ee.Image.constant(10).pow(image.divide(10.0))
        theta_iRad = image.select('angle').multiply(3.141592653589793 / 180).clip(geom)
        phi_iRad = ee.Image.constant(heading).multiply(3.141592653589793 / 180)
        alpha_sRad = ee.Terrain.slope(elevation).select('slope').multiply(3.141592653589793 / 180).setDefaultProjection(proj).clip(geom)
        phi_sRad = ee.Terrain.aspect(elevation).select('aspect').multiply(3.141592653589793 / 180).setDefaultProjection(proj).clip(geom)
        phi_rRad = phi_iRad.subtract(phi_sRad)
        alpha_rRad = (alpha_sRad.tan().multiply(phi_rRad.cos())).atan()
        alpha_azRad = (alpha_sRad.tan().multiply(phi_rRad.sin())).atan()
        gamma0 = sigma0Pow.divide(theta_iRad.cos())

        if model == 'volume':
            corrModel = _volume_model(theta_iRad, alpha_rRad)
        elif model == 'surface':
            corrModel = _surface_model(theta_iRad, alpha_rRad, alpha_azRad)
        elif model == 'direct':
            corrModel = _direct_model(theta_iRad, alpha_rRad, alpha_azRad)

        gamma0_flat = gamma0.divide(corrModel)
        gamma0_flatDB = ee.Image.constant(10).multiply(gamma0_flat.log10()).select(['VV', 'VH'])
        mask = _masking(alpha_rRad, theta_iRad, proj, buffer)
        return gamma0_flatDB.addBands(mask).copyProperties(image)

    return collection.map(_correct)



def slope(my_collection,region):
    tmp = slope_correction(my_collection,region)
    # Apply no data mask    
    # 
    tmp1 = tmp.map(lambda im: im.updateMask(im.select('no_data_mask')))

    # Reduce using median
    tmp2 = tmp1.reduce(ee.Reducer.median())

    # Rename bands
    tmp3 = tmp2.rename(tmp1.first().bandNames())

    # Clip to region
    tmp4= tmp3.clip(region)
    return tmp4




def save_image(image,region,filename="test.tiff",r=10, long_lat=None):
    if os.path.exists("tmp_data/"+filename):
        return 

# Define the export parameters
    if long_lat== None:
        download_url = image.getDownloadURL({
            'scale':r,          # Pixel resolution in meters
            'region': region,   # Region of interest (ee.Geometry or GeoJSON)
            'format': 'GeoTIFF'   # File format     
        })
    else:  
        crs_code = utm_epsg(long_lat[0],long_lat[1])  # EPSG:32632
        download_url = image.getDownloadURL({
            'scale':r,          # Pixel resolution in meters
            'region': region,
            'crs': crs_code,    # Region of interest (ee.Geometry or GeoJSON)
            'format': 'GeoTIFF'   # File format     
        })
    print("Download URL:", download_url)

# Programmatically download the file
    response = requests.get(download_url)

# Save the downloaded file locally
    with open("tmp_data/"+filename, "wb") as file:
        file.write(response.content)


def export_image_to_drive(image, region, filename="test", scale=10, folder="EarthEngineExports"):
    """
    Export an image to Google Drive from Google Earth Engine.

    Parameters:
        image (ee.Image): The image to export.
        region (ee.Geometry): The export region.
        filename (str): The file name prefix (without extension).
        scale (int): Pixel resolution in meters.
        folder (str): The Google Drive folder name.
    """

    task = ee.batch.Export.image.toDrive(
        image=image,
        description=filename,
        folder=folder,
        fileNamePrefix=filename,
        region=region,
        scale=scale,
        maxPixels=1e13,   # allow very large exports
        fileFormat='GeoTIFF'
    )
    
    task.start()
    print(f"Export started: {filename}")
    print("Check progress in the Earth Engine Code Editor 'Tasks' tab or in the Python script if polling is added.")



def read_file(filename,band=1):
# Open the GeoTIFF file
    with rasterio.open("tmp_data/"+filename) as src:
    # Read the raster data into a NumPy array
        numpy_array = src.read(band)  # '1' indicates reading the first band
    return numpy_array,src.transform



def add_s2_ndvi(img):
    ndvi = img.normalizedDifference(['B8','B4']).rename('NDVI')
    # keep original properties like system:time_start
    return img.addBands(ndvi).copyProperties(img,['system:time_start'])



def s2_clear_sky_old(image):
    # Locate SCL product
    scl = image.select('SCL')
    
    # Apply mask to the image
    # Select values: dark area (2), vegetation (4), not vegetated (5), unclassified (7)
    # Removes: Nodata (0), saturated or defected (1), cloud shadows (3), water (6), cloud med. prob (8), cloud high prob. (9), thin cirrus (10), snow (11)
    wanted_pixels = scl.eq(2).Or(scl.eq(4)).Or(scl.eq(5)).Or(scl.eq(7))
    return image.updateMask(wanted_pixels)

def s2_clear_sky(image):
    scl = image.select('SCL')
    # Keep only vegetation, bare soil, water etc.
    mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))   # snow/ice

    return image.updateMask(mask).divide(10000)  # scale reflectance



#def normalize(array):
#    min_val, max_val = np.percentile(array, (2, 98))
#    return np.clip((array - min_val) / (max_val - min_val), 0, 1)


def normalize(band, post_2022=True, lower=2, upper=98, gamma=2.2):
    """
    Convert S2 L2A DN to reflectance and prepare for visualization.
    For PB >= 04.00 (2022-01-25+), subtract the 1000 offset first.
    """
    band = band.astype(np.float32)
    #if post_2022:
    band = band - 1000.0  # radiometric offset (PB 04.00+)

    # scale to reflectance
    band = band / 10000.0
    band = np.clip(band, 0, 1)

    # percentile stretch for natural look
    p_low, p_high = np.percentile(band, (lower, upper))
    band = np.clip((band - p_low) / (p_high - p_low + 1e-6), 0, 1)

    # gamma correction (per band)
    band = np.power(band, 1.0/gamma)
    return band

def make_rgb(R2,R3,R4):
    # Normalize the bands
    image_B2,transform=read_file(R2)
    image_B3=read_file(R3)[0]
    image_B4=read_file(R4)[0]
    image_B2=normalize(image_B2)
    image_B3=normalize(image_B3)
    image_B4=normalize(image_B4)
    image = np.dstack((image_B4, image_B3, image_B2))
    return image,transform



# Function to read a GeoJSON file
def read_geojson(file_path):
    frame=gpd.read_file(file_path)
    return frame
# Example usage



def add_landslides(ax,geojson_data,color="red",a=1.0):
    """
    Function to add landslide polygons to the plot.
    """
    for k,polygons in geojson_data.iterrows():
            polygon=polygons["geometry"]
            if isinstance(polygon,Polygon):
                pixel_coords = [[lon,lat] for lon, lat in polygon.exterior.coords]
            # Create a PolygonPatch and add it to the plot
                patch = PolygonPatch(pixel_coords, edgecolor=color, facecolor='none',alpha=a, linewidth=0.5)
                ax.add_patch(patch)
            elif isinstance(polygon,MultiPolygon): 
                for poly in polygon.geoms:
                    pixel_coords = [[lon,lat] for lon, lat in poly.exterior.coords]
                    # Create a PolygonPatch and add it to the plot
                    patch = PolygonPatch(pixel_coords, edgecolor='blue', facecolor='none', linewidth=0.5)
                    ax.add_patch(patch)
            else:
                for geom in polygon.geoms:
                    if isinstance(geom, Polygon):
                        pixel_coords = [[lon,lat] for lon, lat in geom.exterior.coords]
                        print(pixel_coords)
                        # Create a PolygonPatch and add it to the plot

                        patch = PolygonPatch(pixel_coords, edgecolor='green', facecolor='none', linewidth=0.5)
                        ax.add_patch(patch)
                    else:
                        #print("Unknown geometry type:", geom.xy)
                        pixel_coords= [[lon,lat] for lon, lat in geom.xy]
                    # print(pixel_coords)


                        patch = PolygonPatch(pixel_coords, edgecolor='red', facecolor='red', linewidth=5)




def utm_epsg(lon, lat):
    zone = int((lon + 180) / 6) + 1
    if lat >= 0:
        epsg = 32600 + zone  # northern hemisphere
    else:
        epsg = 32700 + zone  # southern hemisphere
    return f"EPSG:{epsg}"



def create_bounding_box(lon,lat,w_m,h_m):
    """
    Create a bounding box around a point with given width and height in meters.
    
    Parameters:
    lon (float): Longitude of the center point.
    lat (float): Latitude of the center point.
    w_m (float): Width of the bounding box in meters.
    h_m (float): Height of the bounding box in meters.
    
    Returns:
    list: A list of coordinates representing the bounding box in [lon, lat] format.
    """
    # Approximate conversion from meters to degrees
    meters_per_degree_lat = 111320  # Approximate value for latitude
    meters_per_degree_lon = 111320 * np.cos(np.radians(lat))  # Adjust for longitude based on latitude
    
    delta_lat = (h_m / 2) / meters_per_degree_lat
    delta_lon = (w_m / 2) / meters_per_degree_lon
    
    x_min = lon - delta_lon
    x_max = lon + delta_lon
    y_min = lat - delta_lat
    y_max = lat + delta_lat
    # Return the bounding box as a list of coordinates
    return x_min,x_max,y_min,y_max