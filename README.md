# GeoRaster3D

QGIS plugin for 3D analysis and visualization.

## Features

### 1. DEM to 3D Mesh (OBJ / STL)
Export a raster DEM to:
- **OBJ** (universal 3D format, compatible with Blender, MeshLab, etc.)
- **STL** (binary format, ready for 3D printing)

Controls: Z-exaggeration factor, decimation level, band selection.

### 2. Vector Extrusion (Buildings 2D -> 3D)
Extrude 2D polygon layers to 3D buildings using a numeric height attribute.
Outputs:
- **OBJ** with walls, roof and floor faces
- **Shapefile PolygonZ** (wall panels)

### 3. Elevation Profile
Sample elevation along a line layer using a DEM.
Outputs:
- **CSV** (distance, X, Y, Z)
- **Shapefile PointZ** along the profile
- **Interactive chart** (matplotlib, optional)

### 4. LAS/LAZ Point Cloud
Load, inspect and filter LAS/LAZ point clouds.
- Statistics: point count, X/Y/Z ranges, intensity, classifications
- Filters: Z range, intensity range, classification codes
- Outputs: filtered **LAS** + **CSV**
- Requires: `laspy` (`pip install laspy[lazrs]`)

### 5. QGIS 3D Scene
Configure and open the native QGIS 3D scene:
- DEM terrain with resolution and Z-exaggeration control
- Camera pitch, heading and distance
- Solar azimuth and altitude lighting
- Requires QGIS >= 3.16 with 3D module enabled

## Requirements

| Package | Required | Purpose |
|---|---|---|
| numpy | Yes (bundled) | Array processing |
| GDAL/OGR | Yes (bundled) | Raster & vector I/O |
| laspy | Optional | LAS/LAZ support |
| matplotlib | Optional | Profile chart |

Install optional dependencies:
```
pip install laspy[lazrs] matplotlib
```

## Installation

1. Download the ZIP from the [releases page](https://github.com/ibrahimlompo33-coder/GeoRaster3D/releases)
2. QGIS > Extensions > Installer des extensions > Installer depuis un ZIP
3. Select the downloaded ZIP and click Install

## Author

LOMPO Ibrahim — Burkina Faso, West Africa
ibrahimlompo33@gmail.com

## License

GNU GPL v2
