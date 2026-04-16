import geopandas as gpd
import folium

# 1. Load the shapefile
fp = "maps-master/States/Admin2.shp" 
data = gpd.read_file(fp)

# --- DEBUGGING STEP ---
print("Your file's actual columns are:", data.columns.tolist())

# 2. Smart Column Detection
actual_cols = data.columns.tolist()

# Look for State Column
state_col = next((c for c in actual_cols if c.upper() in ['ST_NM', 'ST_NAME', 'STATE']), None)
# Look for District Column (Trying 'DIST' because 'DISTRICT' failed)
dist_col = next((c for c in actual_cols if c.upper() in ['DISTRICT', 'DIST', 'NAME_2', 'DT_NM', 'NAME']), None)

# Build the list of fields that ACTUALLY exist to avoid AssertionError
fields_to_show = []
aliases_to_show = []

if state_col:
    fields_to_show.append(state_col)
    aliases_to_show.append("State:")
if dist_col:
    fields_to_show.append(dist_col)
    aliases_to_show.append("District:")

# 3. Simplify and Fix CRS
data = data.to_crs(epsg=4326) # Ensure lat/long format for Folium
data['geometry'] = data['geometry'].simplify(0.01)

# 4. Create the Map
m = folium.Map(location=[22.5937, 78.9629], zoom_start=5, tiles="CartoDB positron")

# 5. Add the Interactive Layer
folium.GeoJson(
    data,
    name="India Districts",
    style_function=lambda x: {
        "fillColor": "#3186cc",
        "color": "black",
        "weight": 0.5,
        "fillOpacity": 0.4,
    },
    highlight_function=lambda x: {
        "fillColor": "#ffcc00",
        "fillOpacity": 0.7,
    },
    # Use only the fields we confirmed exist
    tooltip=folium.GeoJsonTooltip(
        fields=fields_to_show,
        aliases=aliases_to_show,
        localize=True
    )
).add_to(m)

# 6. Save
m.save("india_interactive_map.html")
print("\nSuccess! Open 'india_interactive_map.html' in your browser.")