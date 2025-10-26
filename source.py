import ee
import requests
import os
import numpy as np
import folium
import tensorflow as tf
import rasterio
from shapely.geometry import shape, Polygon
import json
import math
import matplotlib.pyplot as plt

def s2_clear_sky(image):
    scl = image.select('SCL')
    # Keep only vegetation, bare soil, water etc.
    #mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))   # snow/ice
    mask=scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))#.Or(scl.eq(7)).Or(scl.eq(8))  # vegetation, bare soil, water, unclassified

    return image.updateMask(mask).divide(10000)  # scale reflectance


def save_image(image,region,filename="test.tiff",r=10,folder="tmp_data",long_lat=None):
    if os.path.exists(folder+"/"+filename):
        return 
    image = image.unmask(-9999)
# Define the export parameters
    download_url = image.getDownloadURL({
        'scale':r,          # Pixel resolution in meters
        'region': region,   # Region of interest (ee.Geometry or GeoJSON)
        'format': 'GeoTIFF',
        'formatOptions':{'nodata': -9999}    # File format     
    })
  
    print("Download URL:", download_url)

# Programmatically download the file
    response = requests.get(download_url)

# Save the downloaded file locally
    with open(folder+"/"+filename, "wb") as file:
        file.write(response.content)
        print("response ",response.text[:1500])


def add_s2_ndvi(img):
    ndvi = img.normalizedDifference(['B8','B4']).rename('NDVI')
    # keep original properties like system:time_start
    return img.addBands(ndvi).copyProperties(img,['system:time_start'])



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



def create_percistent_change_data(lon, lat,w_m=1000, h_m=1000,datasett="Hans",name="hans_1",download_folder="tmp_data"):
    

    def mark_down(img,pre_baseline):
        delta_thresh = 0.18    # NDVI drop threshold (positive number)
        ndvi = img.select('NDVI')
        # compute difference to baseline (per-pixel)
        diff = ndvi.subtract(pre_baseline.select('pre_NDVI'))
        is_down = diff.lt(-delta_thresh).rename('is_down')
        # keep time metadata if you want to compute timespan
        return is_down.set('system:time_start', img.get('system:time_start'))
    


    x_min,x_max,y_min,y_max=create_bounding_box(lon,lat,w_m,h_m)
    region = ee.Geometry.Rectangle([x_min, y_min, x_max, y_max])



# Define date ranges for producing the composite images
    if datasett=="Hans":
        pre_start = ee.Date('2023-07-06')
        pre_end = ee.Date('2023-08-06')
        post_start = ee.Date('2023-08-10')
        post_end = ee.Date('2023-09-10')
    elif datasett=="Jolster":
        pre_start = ee.Date('2019-06-01')
        pre_end = ee.Date('2019-07-29')
        post_start = ee.Date('2019-08-01')
        post_end = ee.Date('2019-09-01')

    S2 = ee.ImageCollection('COPERNICUS/S2_SR')

    pre_filtered = S2.filterDate(pre_start, pre_end) \
                 .filterBounds(region) \
                 .map(s2_clear_sky) \
                 .map(add_s2_ndvi).select(['NDVI']) \
                 .map(lambda img: img.clip(region).copyProperties(img, img.propertyNames()))

    pre_image=pre_filtered.median()


# Make S2 Post Image.
    post_filtered = S2.filterDate(post_start, post_end) \
                  .filterBounds(region) \
                  .map(s2_clear_sky) \
                  .map(add_s2_ndvi).select(['NDVI']) \
                  .map(lambda img: img.clip(region).copyProperties(img, img.propertyNames()))
    

    post_image=post_filtered.qualityMosaic('NDVI')
  

    def mark_down(img):
        delta_thresh = 0.18    # NDVI drop threshold (positive number)
        pre_baseline = pre_image.rename('pre_NDVI').clip(region)
        ndvi = img.select('NDVI')
        # compute difference to baseline (per-pixel)
        diff = ndvi.subtract(pre_baseline.select('pre_NDVI'))
        is_down = diff.lt(-delta_thresh).rename('is_down')
        # keep time metadata if you want to compute timespan
        return is_down.set('system:time_start', img.get('system:time_start'))
    

    post_down_col = post_filtered.map(mark_down)
    # Convert boolean images to integers (0/1) then sum across collection
    post_down_int = post_down_col.map(lambda img: img.unmask(0).toInt())

    sum_down = post_down_int.sum().rename('sum_down').clip(region)

     # A simple approach: for post_col, create an image of 1 where NDVI is unmasked, 0 otherwise; then sum
    valid_mask = post_filtered.map(lambda img: img.select('NDVI').mask().rename('valid')).map(lambda im: im.unmask(0).toInt())
    valid_count = ee.ImageCollection(valid_mask).sum().rename('valid_count').clip(region)

    frac_down = sum_down.divide(valid_count) \
                    .where(valid_count.lte(1), 0) \
                    .rename('frac_down')


    #Scaling down to int to be able to download. Should look into if we loose precision here, probably not a big deal for NDVI
    scale_factor =10000
    frac_down=frac_down.multiply(scale_factor).toInt16()

    save_image(frac_down,region, f"frac_down_{name}.tif",r=10,folder=download_folder)





def create_training_data(lon, lat,w_m=1000, h_m=1000,datasett="Hans",name="hans_1",download_folder="tmp_data",longer_dates=False):
    

    x_min,x_max,y_min,y_max=create_bounding_box(lon,lat,w_m,h_m)
    region = ee.Geometry.Rectangle([x_min, y_min, x_max, y_max])



# Define date ranges for producing the composite images
    if longer_dates:
        print("vi her her....")
        if datasett=="Hans":
            pre_start = ee.Date('2023-06-06')
            pre_end = ee.Date('2023-08-06')
            post_start = ee.Date('2023-08-10')
            post_end = ee.Date('2023-10-10')
        elif datasett=="Jolster":
            pre_start = ee.Date('2019-06-29')
            pre_end = ee.Date('2019-07-29')
            post_start = ee.Date('2019-08-01')
            post_end = ee.Date('2019-09-01')
    else:

        if datasett=="Hans":
            pre_start = ee.Date('2023-07-06')
            pre_end = ee.Date('2023-08-06')
            post_start = ee.Date('2023-08-10')
            post_end = ee.Date('2023-09-10')
        elif datasett=="Jolster":
            pre_start = ee.Date('2019-06-29')
            pre_end = ee.Date('2019-07-29')
            post_start = ee.Date('2019-08-01')
            post_end = ee.Date('2019-09-01')
    def mask_s2_clouds(image):
        cloud_prob = ee.Image(image.get('cloud_mask')).select('probability')
        scl = image.select('SCL')
        
        # Mask: remove clouds, shadows, snow
        cloud_mask = cloud_prob.lt(40).focal_min(3)
        scl_mask = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11)).And(scl.neq(6)).focal_min(3)
        mask = cloud_mask.And(scl_mask)
        
        # Apply mask and scale reflectance
        image = image.updateMask(mask).divide(10000)
        
        # Compute NDVI directly here
        ndvi = image.normalizedDifference(['B8', 'B4']).rename('NDVI')
        
        # Keep only NDVI band to save memory
        return ndvi.copyProperties(image, ['system:time_start'])


    def join_s2_and_clouds(sr_col, cloud_col):
        return ee.ImageCollection(ee.Join.saveFirst('cloud_mask').apply(
            primary=sr_col,
            secondary=cloud_col,
            condition=ee.Filter.equals(
                leftField='system:index',
                rightField='system:index'
            )
        ))

 #Sentinel-2 SR Harmonized (surface reflectance)
    s2_sr_pre = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
        .filterBounds(region) \
        .filterDate(pre_start, pre_end)

# Sentinel-2 Cloud Probability
    s2_clouds_pre = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY') \
        .filterBounds(region) \
        .filterDate(pre_start, pre_end)
    
    s2_joined_pre = join_s2_and_clouds(s2_sr_pre, s2_clouds_pre)

    s2_clean_pre = s2_joined_pre.map(mask_s2_clouds)
    pre_image = s2_clean_pre.median().clip(region).select(['NDVI'])




    s2_sr_post = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED') \
        .filterBounds(region) \
        .filterDate(post_start, post_end)

# Sentinel-2 Cloud Probability
    s2_clouds_post = ee.ImageCollection('COPERNICUS/S2_CLOUD_PROBABILITY') \
        .filterBounds(region) \
        .filterDate(post_start, post_end)
    
    s2_joined_post = join_s2_and_clouds(s2_sr_post, s2_clouds_post)

    s2_clean_post = s2_joined_post.map(mask_s2_clouds)
    post_image = s2_clean_post.median().clip(region).select(['NDVI'])

    save_image(pre_image,region, f"pre_ndvi_{name}.tif",r=10,folder=download_folder)
    save_image(post_image,region, f"post_ndvi_{name}.tif",r=10,folder=download_folder)





def show_area(lat,lon,w_m,h_m,landslides_data=None, mymap=None, name="Area",color="blue"):


    x_min,x_max,y_min,y_max=create_bounding_box(lon,lat,w_m,h_m)
    # Rectangle bounds
    bounds = [
        [y_min,x_min],  # bottom-left
        [y_max, x_max],  # top-right
    ]

    # Create map
    if mymap is None:
        mymap = folium.Map(location=[lat, lon], zoom_start=10)#, tiles="CartoDB positron")
    # Add rectangle
    folium.Rectangle(
        bounds=bounds,
        color=color,
        weight=2,
        fill=True,
        fill_opacity=0.0,
    ) .add_to(mymap)

    # Add center marker
    folium.Marker([lat, lon], popup=name).add_to(mymap)

    if landslides_data is not None:
        folium.GeoJson(
            landslides_data,
            name="landslides").add_to(mymap)
    return mymap




    
def add_one_dataset(name, data_folder,folder_name,include_agumentation=False,area="Hans",return_raw=False):
    
    import scipy.ndimage as nd


    def fill_nans_smooth_edges(arr, sigma=5, fill_value=None):
        arr = arr.copy()
        nan_mask = np.isnan(arr)
        
        # Step 1: Choose fill value for NaN interiors
        if fill_value is None:
            # Use the median of valid pixels as a neutral constant
            fill_value = np.nanmedian(arr)
        arr_filled = np.where(nan_mask, fill_value, arr)
        
        # Step 2: Smooth only near edges using a Gaussian blend
        # Create a soft transition mask (distance-based weight)
        dist = nd.distance_transform_edt(nan_mask)
        weight = np.exp(-dist**2 / (2 * sigma**2))  # Gaussian decay from edge
        print("her")
        # Step 3: Blur the original array to create a soft-edge version
        blurred = nd.gaussian_filter(arr_filled, sigma=sigma)
        print("her igjen")
        # Step 4: Blend between original and blurred
        result = np.where(nan_mask, (1 - weight) * arr_filled + weight * blurred, arr)
        
        return result
    diff_ndvi_data = []
    pre_ndvi_data = []
    post_ndvi_data = []
    coordinates = []
    frac_down=[]
    y_data = []
    # Open the GeoTIFF file
    scale_factor = 10000.0
    print("her 1")

    # Open the GeoTIFF file
    with rasterio.open(f'{data_folder}/pre_ndvi_{name}.tif') as dataset:
        map_image_pre_ndvi = dataset.read(1)  # Read the single grayscale band
        map_image_pre_ndvi = np.where(map_image_pre_ndvi == -9999, np.nan, map_image_pre_ndvi)
        #map_image_pre_ndvi = map_image_pre_ndvi.astype(float) / scale_factor
        transform = dataset.transform

    # Open the GeoTIFF file
    with rasterio.open(f'{data_folder}/post_ndvi_{name}.tif') as dataset:

        map_image_post = dataset.read(1)  # Read the single grayscale band
        map_image_post = np.where(map_image_post == -9999, np.nan, map_image_post)
        #map_image_post = map_image_post.astype(float) / scale_factor

    # Open the GeoTIFF file
    with rasterio.open(f'{data_folder}/frac_down_{name}.tif') as dataset:
        map_image_frac = dataset.read(1)  # Read the single grayscale band
        map_image_frac = np.where(map_image_frac == -32768, np.nan, map_image_frac)
        map_image_frac = map_image_frac.astype(float) / scale_factor
    

    if area=="Hans":
        with open('data/hans.geojson') as f:
            geojson_data = json.load(f)
    elif area=="Jolster":
        with open('data/Jolster_LS.geojson') as f:
            geojson_data = json.load(f)
    print("her 2")
# Get number of rows and columns
    rows, cols = map_image_post.shape

    # Get x (longitude) coordinates for the center of each column
    lon = np.array([transform * (c + 0.5, 0.5) for c in range(cols)])[:, 0]

    # Get y (latitude) coordinates for the center of each row   
    lat = np.array([transform * (0.5, r + 0.5) for r in range(rows)])[:, 1]

    polygons = [shape(feature['geometry']) for feature in geojson_data['features']]


    # Create an empty mask
    mask_hans = np.zeros((dataset.height, dataset.width), dtype=np.int64)
    # Rasterize the polygons
    for polygon in polygons:
        mask_hans |= rasterio.features.rasterize(
            [(polygon, 1)],
            out_shape=(dataset.height, dataset.width),
            transform=dataset.transform
        )
    map_image_diff_ndvi = map_image_post - map_image_pre_ndvi

    map_image_post=np.nan_to_num(map_image_post, nan=0.5)
    map_image_pre_ndvi=np.nan_to_num(map_image_pre_ndvi, nan=0.0)
    map_image_diff_ndvi=np.nan_to_num(map_image_diff_ndvi, nan=0.0)


    print("her igjen 3")

    if return_raw:
        return map_image_diff_ndvi,map_image_pre_ndvi,map_image_post,map_image_frac,mask_hans
    tf.keras.backend.clear_session()
    pre_ndvi_hans= np.expand_dims(map_image_pre_ndvi, axis=-1)  # Add channel dimension
    post_ndvi_hans= np.expand_dims(map_image_post, axis=-1)  # Add channel dimension
    sum_frac_hans= np.expand_dims(map_image_frac, axis=-1)  # Add channel dimension
    
    y_hans = np.expand_dims(mask_hans,axis=-1)
    p_1_hans=math.floor(map_image_post.shape[0]/256)
    p_2_hans=math.floor(map_image_post.shape[1]/256)

    dict_for_indexes={}
    idx=-1
    idx_valid=-1
    for i in range(p_1_hans):
        for k in range(p_2_hans): 
            idx+=1                       
            tmp_y=y_hans[256*i:256*(i+1),256*k:256*(k+1)]
            if np.sum(tmp_y)==0:
                continue
            idx_valid+=1
            dict_for_indexes[idx_valid]=idx
            tmp_frac=sum_frac_hans[256*i:256*(i+1),256*k:256*(k+1)]
            
            tmp_pre=pre_ndvi_hans[256*i:256*(i+1),256*k:256*(k+1)]
            tmp_post=post_ndvi_hans[256*i:256*(i+1),256*k:256*(k+1)]
        
            tmp_diff=tmp_post-tmp_pre
            
            diff_ndvi_data.append(tmp_diff)
            pre_ndvi_data.append(tmp_pre)
            post_ndvi_data.append(tmp_post)
            frac_down.append(tmp_frac)
            y_data.append(tmp_y)
            coordinates.append((lat[256*i+128],lon[256*k+128]))
            if include_agumentation:
                for angle in [45,90,135]:
                    tmp_rot_diff, tmp_y_rot = rotate_image_and_mask(tmp_diff, tmp_y, angle)
                    tmp_rot_pre, _ = rotate_image_and_mask(tmp_pre, tmp_y, angle)
                    tmp_rot_post, _ = rotate_image_and_mask(tmp_post, tmp_y, angle)
                    tmp_frac, _ = rotate_image_and_mask(tmp_frac, tmp_y, angle)
                    diff_ndvi_data.append(tmp_rot_diff)
                    pre_ndvi_data.append(tmp_rot_pre)
                    post_ndvi_data.append(tmp_rot_post)
                    frac_down.append(tmp_frac)
                    y_data.append(tmp_y_rot)

         
    combined_all = [np.concatenate([d, p,q,r], axis=-1)
            for d, p,q,r in zip(diff_ndvi_data,pre_ndvi_data,post_ndvi_data,frac_down)]#,diff_bsi_data)]    
    X_train_all = np.stack(combined_all, axis=0)  # shape: (744, 256, 256, 3)
    y_train = np.stack(y_data).astype(np.uint8)   # shape (3136, 256, 256, 1)
    np.save(f"{folder_name}/X_train_all{name}.npy", X_train_all)
    
    X_train_ndvi=np.array(diff_ndvi_data)
    np.save(f"{folder_name}/X_train_ndvi{name}.npy", X_train_ndvi)
    
    combined_ndvi_frac = [np.concatenate([d,p], axis=-1)
            for d,p in zip(diff_ndvi_data,frac_down)]   
    X_train_ndvi_frac = np.stack(combined_ndvi_frac, axis=0)  # shape: (744, 256, 256, 3)
    np.save(f"{folder_name}/X_train_ndvi_frac{name}.npy", X_train_ndvi_frac)

    np.save(f"{folder_name}/y_train{name}.npy", y_train)

    coordinates = np.array(coordinates)
    np.save(f"{folder_name}/coordinates_{name}.npy",coordinates)
    np.save(f"{folder_name}/frac_down_{name}.npy",frac_down)
    print("write to file done")
    return dict_for_indexes,p_1_hans,p_2_hans


def rotate_image_and_mask(image, mask, angle_deg):
    angle_rad = tf.cast(angle_deg * math.pi / 180.0, tf.float32)  # ensure float32
    """Rotate image with bilinear interpolation, mask with nearest neighbor."""
    image_rot = rotate_tensor(image, angle_rad, interpolation='BILINEAR')
    mask_rot  = rotate_tensor(mask,  angle_rad, interpolation='NEAREST')
    return image_rot, mask_rot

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



def save_epoch(epoch,epoch_file):
    with open(epoch_file, "w") as f:
        f.write(str(epoch))

def load_epoch(epoch_file):
    if os.path.exists(epoch_file):
        with open(epoch_file, "r") as f:
            return int(f.read())
    return 0  # start fresh


def rgb_image(lon, lat,w_m=1000, h_m=1000,datasett="Hans",pre=False,name="hans_1",folder="tmp_data"):
    x_min,x_max,y_min,y_max=create_bounding_box(lon,lat,w_m,h_m)
    region = ee.Geometry.Rectangle([x_min, y_min, x_max, y_max])


    if datasett=="Hans":
        pre_start = ee.Date('2023-07-06')
        pre_end = ee.Date('2023-08-06')
        post_start = ee.Date('2023-08-10')
        post_end = ee.Date('2023-09-10')
    elif datasett=="Jolster":
        pre_start = ee.Date('2019-07-01')
        pre_end = ee.Date('2019-07-29')
        post_start = ee.Date('2019-08-01')
        post_end = ee.Date('2019-09-01')


    def mask_s2_clouds(image):
        scl = image.select('SCL')
        cloud_mask = (
            scl.eq(3)  # cloud shadow
            .Or(scl.eq(9))  # clouds
            .Or(scl.eq(10)) # cirrus
            .Or(scl.eq(11)) # snow
        )
        return image.updateMask(cloud_mask.Not())


   
# Load Sentinel-2 SR collection
    if pre:
        collection = (
            ee.ImageCollection('COPERNICUS/S2_SR')
            .filterBounds(region)
            .filterDate(pre_start, pre_end)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 50))
        )
    else:
        collection = (
            ee.ImageCollection('COPERNICUS/S2_SR')
            .filterBounds(region)
            .filterDate(post_start, post_end)
            .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 70))
        )
   

    cloud_free = collection.map(mask_s2_clouds)
    if pre: 
        cloud_free_sorted = cloud_free.sort('system:time_start', False)
    else: 
        cloud_free_sorted = cloud_free.sort('system:time_start', True)
    cloud_free_sorted = cloud_free_sorted.select(['B2', 'B3', 'B4', 'B8'])
# Create median composite
    composite = cloud_free_sorted.mosaic().clip(region)


# Select RGB bands
    rgb = composite.select(['B2'])   
    save_image(rgb,region, f"B2_{name}.tif",r=10, folder=folder)

    rgb = composite.select(['B3'])
    save_image(rgb,region, f"B3_{name}.tif",r=10, folder=folder)

    rgb = composite.select(['B4'])
    save_image(rgb,region, f"B4_{name}.tif",r=10, folder=folder)

    rgb = composite.select(['B4', 'B3', 'B2'])

    return rgb,region





def make_rgb(R2,R3,R4,folder=None):

    # Normalize the bands
    if folder==None:
        image_B2,transform=read_file(R2)
        image_B3=read_file(R3)[0]
        image_B4=read_file(R4)[0]
    else:
        image_B2,transform=read_file(R2,folder=folder)
        image_B3=read_file(R3,folder=folder)[0]
        image_B4=read_file(R4,folder=folder)[0]
 
    print(image_B2.shape,image_B3.shape,image_B4.shape)
    image = np.dstack((image_B4, image_B3, image_B2))
    return image,transform




def read_file(filename,band=1,folder="tmp_data"):
# Open the GeoTIFF file
    with rasterio.open(folder+"/"+filename) as src:
    # Read the raster data into a NumPy array
        numpy_array = src.read(band)  # '1' indicates reading the first band
    return numpy_array,src.transform




def show_results(index,model,X_train,y_train,rgb_index,rgb_image_pre,rgb_image_post,p1,p2,threshold=0.0001,mask=None):
    image=rgb_index[index]
    i=int(image/p2)
    k=image-i*p2
    mask=mask[256*i:256*(i+1),256*k:256*(k+1)]
    index_e=index*4
    d=X_train[index_e]
    d=tf.expand_dims(d, axis=0)

    p=model.predict(d)
    p = p[0, :, :, 0]
    p = (p > threshold).astype(np.float32)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    coordinates_predicted = np.argwhere(p > threshold) 

    im=axes[0][0].imshow(X_train[index_e, :, :, 0], cmap="grey",vmin=-1,vmax=1)#,norm=norm)
    axes[0][0].set_title("Diff ndvi")
    colors = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # lime
    "#17becf",  # cyan
    "#393b79",  # navy blue
    "#637939",  # olive green
    "#8c6d31",  # dark gold
    "#843c39",  # maroon
    "#7b4173",  # plum
    "#3182bd",  # steel blue
    "#31a354",  # medium green
    "#e6550d",  # dark orange
    "#756bb1",  # lavender purple
    "#636363",  # dark gray
]
    
    print("how many nan values predicted:",np.sum(np.isnan(X_train[index_e, :, :, 0])))
    im=axes[0][1].imshow(X_train[index_e, :, :, 0], cmap="grey",vmin=-1,vmax=1,alpha=0.3)#,norm=norm)
    im=axes[0][2].imshow(X_train[index_e, :, :, 0], cmap="grey",vmin=-1,vmax=1,alpha=0.3)#,norm=norm)

    polygon_ids = np.unique(mask)
    polygon_ids = polygon_ids[polygon_ids != 0]

    for i, pid in enumerate(polygon_ids):
        # Find row/col indices for this polygon
        rows, cols = np.nonzero(mask == pid)

        axes[0,1].scatter(cols, rows, s=3, color=colors[i % len(colors)], label=f'ID {pid}')
        coords = [[r, c] for r, c in zip(rows, cols)]
        set_cords = set(map(tuple, coords))
        set_pred = set(map(tuple, coordinates_predicted))
        intersection = np.array(list(set_cords.intersection(set_pred)))
        coverage=len(intersection)/len(set_cords)
        if len(intersection) >0:# and coverage>0.2:
            axes[0,2].scatter(intersection[:,1],intersection[:,0],s=3, color=colors[i % len(colors)], label=f'Polygon {pid}')
        
    axes[0][1].set_title("True landslide locations")
    axes[0][2].set_title("Predicted landslide locations")

    fig.colorbar(im)

    coordinates_predicted = np.argwhere(p > threshold)   


    a=rgb_index[index]
    print(a)
    i=int(a/p2)
    k=a-i*p2
    print(i,k)
    axes[1][0].imshow(rgb_image_pre[256*i:256*(i+1),256*k:256*(k+1),:])
    axes[1][0].set_title("RGB image before")

    axes[1][1].imshow(rgb_image_post[256*i:256*(i+1),256*k:256*(k+1),:])
    axes[1][1].set_title("RGB image after")



    im_frac=axes[1][2].imshow(X_train[index_e, :, :, 3], cmap="grey")#,norm=norm)
    axes[1][2].set_title("Persistent change fraction")
    fig.colorbar(im_frac)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels,
           loc='upper left',             # legend placement
           bbox_to_anchor=(0.3, .99),    # position outside the right edge
           title='Legend',
           markerscale=5)

    plt.tight_layout()



def get_hans_polygon_list():

    # --- Load your raster ---
    from rasterio import features

    with rasterio.open('investigate/pre_ndvi_hans_multi_1.tif') as dataset:
        map_image_pre_ndvi = dataset.read(1)  # Read single band
        map_image_pre_ndvi = np.where(map_image_pre_ndvi == -9999, np.nan, map_image_pre_ndvi)
        transform = dataset.transform
        height, width = dataset.height, dataset.width

    # --- Load polygons ---
    with open('data/hans.geojson') as f:
        geojson_data = json.load(f)

    polygons = [shape(feature['geometry']) for feature in geojson_data['features']]

    # --- Rasterize polygons with unique IDs ---
    shapes = [(poly, i+1) for i, poly in enumerate(polygons)]
    mask = features.rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,          # background value
        dtype=np.uint16  # can store many IDs safely
    )

    # --- Create dictionary of polygon IDs to coordinates ---
    polygon_coords = {}  # key = polygon ID, value = list of (lon, lat)

    # Get row/col indices of non-zero pixels
    rows, cols = np.nonzero(mask)

    for r, c in zip(rows, cols):
        poly_id = mask[r, c]
        if poly_id == 0:
            continue  # skip background
        # Convert row/col to x/y (longitude/latitude)
        x, y = rasterio.transform.xy(transform, r, c, offset='center')
        print(r,c)
        if poly_id not in polygon_coords:
            polygon_coords[poly_id] = []
        polygon_coords[poly_id].append((r, c))
    return mask,polygon_coords



def get_jolster_polygon_list():

    # --- Load your raster ---
    from rasterio import features

    with rasterio.open('investigate/pre_ndvi_jolster_1.tif') as dataset:
        map_image_pre_ndvi = dataset.read(1)  # Read single band
        map_image_pre_ndvi = np.where(map_image_pre_ndvi == -9999, np.nan, map_image_pre_ndvi)
        transform = dataset.transform
        height, width = dataset.height, dataset.width

    # --- Load polygons ---
    with open('data/Jolster_LS.geojson') as f:
        geojson_data = json.load(f)

    polygons = [shape(feature['geometry']) for feature in geojson_data['features']]

    # --- Rasterize polygons with unique IDs ---
    shapes = [(poly, i+1) for i, poly in enumerate(polygons)]
    mask = features.rasterize(
        shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,          # background value
        dtype=np.uint16  # can store many IDs safely
    )

    # --- Create dictionary of polygon IDs to coordinates ---
    polygon_coords = {}  # key = polygon ID, value = list of (lon, lat)

    # Get row/col indices of non-zero pixels
    rows, cols = np.nonzero(mask)

    for r, c in zip(rows, cols):
        poly_id = mask[r, c]
        if poly_id == 0:
            continue  # skip background
        # Convert row/col to x/y (longitude/latitude)
        x, y = rasterio.transform.xy(transform, r, c, offset='center')
        if poly_id not in polygon_coords:
            polygon_coords[poly_id] = []
        polygon_coords[poly_id].append((r, c))
    return mask,polygon_coords




from scipy import ndimage
def keep_clusters_in_order(coords, min_size=2):
    coords = np.asarray(coords, dtype=int)
    if coords.size == 0:
        return coords

    rows, cols = coords[:,0], coords[:,1]
    shape = (rows.max() + 1, cols.max() + 1)
    mask = np.zeros(shape, dtype=bool)
    mask[rows, cols] = True

    structure = np.array([[0,1,0],
                          [1,1,1],
                          [0,1,0]], dtype=int)
    labeled, _ = ndimage.label(mask, structure=structure)
    counts = np.bincount(labeled.ravel())

    # Valid labels (excluding background 0)
    valid_labels = np.nonzero(counts >= min_size)[0]
    valid_labels = set(valid_labels[valid_labels != 0])

    # For each original coordinate keep it if its label is valid
    labels_at_coords = labeled[rows, cols]
    keep_mask = np.array([lab in valid_labels for lab in labels_at_coords], dtype=bool)

    return coords[keep_mask]