# Input data

Set every entry of `paths` in `config/config.yaml`. `python -m geofusion check` lists what is still missing.
Any coordinate reference system is accepted, as long as the file declares one. Everything is reprojected to
EPSG:32630 on a 10 m grid.

| Key | Content | Format | Notes |
|---|---|---|---|
| `study_area` | Outline of the study area | Polygon | Defines the pixels that are used |
| `wards` | Ward boundaries (22 in Chelmsford) | Polygon | `id_field` is the column with the ward code |
| `labels` | EA Risk of Flooding from Rivers and Sea | Polygon | `risk_field` is the column with High, Medium, Low, Very Low |
| `R1` | LiDAR DEM | Raster | One file, or a folder of tiles |
| `R2` | Land cover | Raster of class codes | Codes are grouped in `harmonisation.landcover.classes` |
| `R3` | Sentinel-2 L2A, three dates | One folder per date | The unpacked `.SAFE` product, or any folder that matches `harmonisation.sentinel2.files` |
| `V1` | OS river network | Lines | |
| `V2` | OS road network | Lines | OS MasterMap in Leeds |
| `V3` | EA Flood Map for Planning, Flood Zone 3 | Polygon | |
| `V4` | EA Flood Map for Planning, Flood Zone 2 | Polygon | |
| `V5` | EA future flood scenario | Polygon | Input only, never used for labels |

`path` can be a file, a folder of rasters or a glob pattern. `date` is the acquisition or publication date. It
is the timestamp of Equation 1 and is required, because the provenance score checks it.

Two optional keys help with files that hold more than one product:

```yaml
V3: {path: /data/flood_map.gpkg, date: 2024-05-01, layer: flood_zones, where: {field: flood_zone, values: [FZ3]}}
```

## Notes

- The land-cover codes in the configuration follow the UKCEH Land Cover Map. Change the groups if you use
  another product.
- The Sentinel-2 reflectance scale and offset are read from `MTD_MSIL2A.xml`, so products from before and after
  processing baseline 04.00 can be mixed.
- Layers are read with a margin around the study area (`edge_buffer_m`). Give the DEM, river and road files the
  same margin if you can, so that flow accumulation and distances are right at the border.
- Study-area pixels that lie in no ward are left out, and their number is logged.
- The Leeds data comes from the Environment Agency at <https://environment.data.gov.uk/>.
