#!/opt/anaconda3/bin/python3.13
'''
Script generates a 3D map of the 850 hPa geopotential height isobaric surface.
The 3D surface plots above a 2d basemap of North America. The basemap includes
the geopotential height contours, fronts, highs and lows.
Data sources are:
https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/catalog.html
https://www.wpc.ncep.noaa.gov/discussions/
Metpy Mondays is heavily levereged for this project.
'''

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import geopandas as gpd
import scipy.ndimage as ndimage
import re
import os

from pathlib import Path
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from siphon.catalog import TDSCatalog
from xarray.backends import NetCDF4DataStore
from matplotlib.collections import LineCollection
from mpl_toolkits.basemap import Basemap
from matplotlib.collections import PolyCollection
from metpy.io import parse_wpc_surface_bulletin
from io import BytesIO
from metpy import plots
from metpy.calc import find_peaks
from metpy.units import units
from os import path

def plot_weather_data(img_path):
    # Define query box over North America
    min_lat, max_lat = 15.0, 60.0
    min_lon, max_lon = 225, 300

    ##Get Surface discussions data for fronts
    # Define mapping area
    map = Basemap(llcrnrlon=min_lon, llcrnrlat=min_lat, urcrnrlon=max_lon, urcrnrlat=max_lat)

    # Open and parse surface discussions
    url = f'https://www.wpc.ncep.noaa.gov/discussions/codsus'

    with urllib.request.urlopen(url) as response:
        content = response.read()

    # Sometimes the codsus data has spurious characters mixed in with the data,
    # such as -'s and x's.
    # Remove hyphens directly from the bytes sequence from codsus data
    clean_content = content.replace(b'-', b'')

    # Replace 'x...' strings from the bytes sequence from codsus data with '1'
    # i.e., HIGHS 1026 4706 xxx 3834 1024 3335
    modified_content = re.sub(b'x+', b'1', clean_content)

    #Parse codsus data
    df_wpc_clean = parse_wpc_surface_bulletin(BytesIO(modified_content))

    # Need to determine the datetime value represented by the codsus file. This
    # datetime value will be used to create the TDSCatalog query.
    # Extract "VALID 112118Z" and convert it to a datetime with an associated timezone.

    # Get "VALID" date from codsus file
    valid_pd = df_wpc_clean['valid'].unique()

    # Change to pandas.Timestamp object
    valid_pd = valid_pd[0]

    # Change pandas.Timestamp object to datetime.datetime object
    valid_dt = valid_pd.to_pydatetime()

    # Convert codsus timezone-naive datetime to UTC
    valid_utc = valid_dt.replace(tzinfo=timezone.utc)

    # Extract datetime values
    year = int(valid_utc.strftime('%Y'))
    month = int(valid_utc.strftime('%m'))
    day = int(valid_utc.strftime('%d'))
    hour = int(valid_utc.strftime('%H'))

    # Get Mountain Time zone equivalent,
    # Used in the plot heading
    den_tz = ZoneInfo("America/Denver")
    den_time = valid_utc.astimezone(den_tz)

    ###Get 0.25 degree NetCDF data
    cat = TDSCatalog('https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/catalog.xml')
    ncss = cat.datasets['Best GFS Quarter Degree Forecast Time Series'].subset()
    query = ncss.query()

    # Define NetCDF query
    # query.lonlat_box(west=225, east=300, south=min_lat, north=max_lat)
    query.lonlat_box(west=min_lon, east=max_lon, south=min_lat, north=max_lat)
    query.time(datetime(year, month, day, hour, 0))
    query.accept('netcdf4')
    query.variables('Geopotential_height_isobaric')
    query.add_lonlat()
    query.vertical_level(85000)

    '''
    Using NetCDF4DataStore to avoid the following "assignment" error 
    when trying to plot 3D surface from netcdf file.

        x_like[x_like > 180] -= 360
        ~~~~~~^^^^^^^^^^^^^^
    ValueError: assignment destination is read-only
    '''
    # Get data
    raw_data = ncss.get_data(query)
    data_store = NetCDF4DataStore(raw_data)
    ds = xr.open_dataset(data_store)

    # convert grib xarray to xarray dataframe
    df = ds.to_dataframe()

    # Create bounding box for surface discussion data
    # Otherwise, fronts spill out of the map area
    #gdf = gpd.GeoDataFrame(df_wpc, geometry=df_wpc['geometry'])
    gdf = gpd.GeoDataFrame(df_wpc_clean, geometry=df_wpc_clean['geometry'])
    filtered_gdf = gdf.cx[-135: -60, 15: 60]

    # Pivot the dataframe of the NetCDF data to create a 2D matrix for the 3D surface matrix
    surf_mat = df.pivot_table(index='latitude', columns='longitude',
                              values='Geopotential_height_isobaric',
                              aggfunc='first')

    # Create coordinate grids (X, Y)
    X, Y = np.meshgrid(((surf_mat.columns)), surf_mat.index)
    Z = surf_mat.values

    # Draw and discard a dummy 2D figure and axes objects so that country and states can draw on basemap
    dummy_fig, dummy_ax = plt.subplots()
    map.drawcountries(ax=dummy_ax)
    map.drawstates(ax=dummy_ax)
    plt.close(dummy_fig)

    # Create the 3D surface plot
    fig = plt.figure(figsize=(10, 10), constrained_layout=True)
    ax = fig.add_subplot(1, 1, 1, projection='3d')

    # Create and add boundary LineCollections on basemap
    coastlines = LineCollection(map.coastsegs, linewidth=0.4, color='black')
    countries = LineCollection(map.cntrysegs, linewidth=0.4, color='black')
    states = LineCollection(map.statesegs, linewidth=0.3 , color='black')

    ax.add_collection3d(coastlines, zs=1000, autolim=False)
    ax.add_collection3d(countries, zs=1000, autolim=False)
    ax.add_collection3d(states, zs=1000, autolim=False)

    ##Color Land and Oceans by coloring the polygons
    polys = []
    for polygon in map.landpolygons:
        polys.append(polygon.get_coords())

    # This fills NA land polygons with colors
    lc = PolyCollection(polys, edgecolor='black', linewidth=0.3, facecolor='brown', alpha=.05, closed=False)
    lcs = ax.add_collection3d(lc, zs=999.9)  # set zero zs

    # Create underlying blue color rectangle
    # It's `zs` value is 999.8, so it is plotted below land polygons, -135: -60, 15: 60
    bpgon = np.array([[225, 15],
                      [225, 60],
                      [300, 60],
                      [300, 15]])

    polys2 = []
    polys2.append(bpgon)
    lc2 = PolyCollection(polys2, edgecolor='none', linewidth=0.1, facecolor='blue', alpha=.02, closed=False)  # 445599
    lcs2 = ax.add_collection3d(lc2, zs=999.8)  # set negative zs value

    # Plot 3D surface
    surf = ax.plot_surface(X, Y, Z, cmap='coolwarm', edgecolor='none', alpha=0.5, vmin=1400, vmax=1600)

    # Draw contours on basemap
    ax.contour(X, Y, Z, 10, zdir='z', offset=1000, colors='black', linewidths=0.15)
    # Draw contours on 3D surface
    ax.contour(X, Y, Z, 10, zdir='z', colors='black', linestyles='dashed', linewidths=0.25)

    # Add labels and title
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_zlabel('Geopotential Height Isobaric - 850 hPa')

    fig.colorbar(surf, shrink=0.5, aspect=20, label='meters')

    # Draw surface discussions on basemap
    # Apply Gaussian filter to data. Removes extra H's and L's
    gph_850 = ds.Geopotential_height_isobaric.metpy.sel(vertical=850 * units.hPa).squeeze()
    smooth_gph_850 = ndimage.gaussian_filter(gph_850.values, sigma=1.3, order=0)

    h_y, h_x = find_peaks(smooth_gph_850)
    l_y, l_x = find_peaks(smooth_gph_850, maxima=False)

    high_lons = gph_850.metpy.x.isel(longitude=h_x)
    high_lats = gph_850.metpy.y.isel(latitude=h_y)

    low_lons = gph_850.metpy.x.isel(longitude=l_x)
    low_lats = gph_850.metpy.y.isel(latitude=l_y)

    #Chose blue Ls and red Hs because the matched better with the coolwarm cmap of the surface.
    for x, y in zip(low_lons, low_lats):
        ax.text(x, y, z=1000, s='L', color='blue', fontsize=16, alpha=0.5)

    for x, y in zip(high_lons, high_lats):
        ax.text(x, y, z=1000, s='H', color='red', fontsize=16, alpha=0.5)

    ax.set_xlim(225, 300)
    ax.set_ylim(15, 60)
    ax.set_zlim(bottom=1000, top=2000)

    # Plot dummy Front values to be able to have a consistent legend
    ax.plot([60, 65], [15, 20], 1000, linewidth=1, color='red', label='Warm Front')
    ax.plot([60, 65], [15, 20], 1000, linewidth=1, color='red', label='Cold Front')
    ax.plot([60, 65], [15, 20], 1000, linewidth=1, color='red', label='Stationary Front')
    ax.plot([60, 65], [15, 20], 1000, linewidth=1, color='red', label='Occluded Front')
    ax.plot([60, 65], [15, 20], 1000, linewidth=1, color='red', label='Trough')

    #Setup for front styles
    feature_names = ['WARM', 'COLD', 'STNRY', 'OCFNT', 'TROF']

    feature_styles = [{'linewidth': 1, 'color': 'red', 'label': 'Warm Front'},
                      {'linewidth': 1, 'color': 'blue', 'label': 'Cold Front'},
                      {'linewidth': 1, 'color': 'green', 'label': 'Stationary Front'},
                      {'linewidth': 1, 'linestyle': 'dashed', 'color': 'purple', 'label': 'Occluded Front'},
                      {'linewidth': 2, 'linestyle': 'dashed', 'color': 'darkorange', 'label': 'Trough'}]

    # Plot fronts on basemap
    for name, style in zip(feature_names, feature_styles):
        f = filtered_gdf[filtered_gdf['feature'] == name]
        coords = f.get_coordinates(index_parts=True)
        for index in f.index:
            geom_coords = np.array(gdf.geometry.iloc[index].coords)
            ax.plot((geom_coords[:, 0] + 360), geom_coords[:, 1], 1000, axlim_clip=True, **style)

    #Create a Fronts legend
    handles, labels = plt.gca().get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    plt.legend(unique_labels.values(), unique_labels.keys(), loc='lower right')

    #Configure and plot titles
    my_sup_title = "Geopotential Height Isobaric - 850 hPa"
    my_title = f"{den_time.strftime('%a, %m/%d/%Y %H:%M %Z')} ({valid_utc.strftime('%Y%m%d_%H%M %Z')} UTC)"
    ax.text2D(x=0.5, y=0.94, s=my_sup_title, fontsize=20, ha="center", transform=fig.transFigure)
    ax.text2D(x=0.5, y=0.91, s=my_title, fontsize=16, ha="center", transform=fig.transFigure)

    #Reference data sources
    plt.figtext(0.03, 0.02, "Data sources:\n"
                            "https://thredds.ucar.edu/thredds/catalog/grib/NCEP/GFS/Global_0p25deg/catalog.html\n"
                            "https://www.wpc.ncep.noaa.gov/discussions/", fontsize=8)

    #Plot Unidata and MetPy logos
    plots.add_metpy_logo(fig, x=20, y=55, size='small')
    plots.add_unidata_logo(fig, x=100, y=55, size='small')

    #Save png image of plot
    my_plt = f"{image_dir}/gph_plot.png"
    plt.savefig(my_plt)

# Show 3D plot on screen. Can rotate 3D plot by dragging within the plot box.
    plt.show()
    plt.close('all')
    return my_plt

now = datetime.now()
print(f"\nScript start time: {now}")

# Define directory paths
script_dir = Path(__file__).resolve().parent
image_dir = Path(script_dir / "image")

print(f"\nimage_dir: {image_dir}")

if not path.isdir(image_dir):
    os.mkdir(image_dir)
    print(f"Created directory:\n{image_dir}")
else:
    print("Directory already exists")
# Call sub to generate plot
my_plot = plot_weather_data(image_dir)

