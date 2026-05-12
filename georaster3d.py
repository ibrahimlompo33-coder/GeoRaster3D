# -*- coding: utf-8 -*-
# =============================================================================
#  GeoRaster3D v1.0.0
#  Author  : LOMPO Ibrahim
#  License : GNU GPL v2
# =============================================================================
"""
GeoRaster3D - Plugin QGIS pour l'analyse et la visualisation 3D.
Onglets :
  1. Export DEM -> Mesh 3D (OBJ / STL)
  2. Extrusion Vecteur (polygones 2D -> OBJ 3D)
  3. Profil Altimetrique (ligne + DEM -> CSV / PointZ shapefile)
  4. Nuage de Points LAS/LAZ (stats + filtre)
  5. Scene 3D QGIS (terrain, camera, eclairage)
"""

import csv
import math
import os
import struct
import tempfile
import threading

import numpy as np
from osgeo import gdal, ogr

from qgis.core import (
    Qgis,
    QgsApplication,
    QgsMessageLog,
    QgsProject,
    QgsTask,
    QgsWkbTypes,
)
from qgis.PyQt.QtCore import Qt, QVariant
from qgis.PyQt.QtGui import QColor, QIcon
from qgis.PyQt.QtWidgets import (
    QAction,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
try:
    import laspy
    HAS_LASPY = True
except ImportError:
    HAS_LASPY = False

try:
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    from matplotlib.figure import Figure
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

try:
    from qgis._3d import (
        Qgs3DMapCanvas,
        Qgs3DMapSettings,
        QgsDemTerrainSettings,
    )
    HAS_3D = True
except ImportError:
    HAS_3D = False

# =============================================================================
# Globals
# =============================================================================
_LOG_TAG = "GeoRaster3D"
_TMP_REGISTRY: list = []
_TMP_LOCK = threading.Lock()


def _log(msg, level=Qgis.Info):
    QgsMessageLog.logMessage(str(msg), _LOG_TAG, level)


def _tmp(ext=".tmp"):
    t = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    p = t.name
    t.close()
    with _TMP_LOCK:
        _TMP_REGISTRY.append(p)
    return p


def _safe_delete(path):
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


# =============================================================================
# Geometry utilities
# =============================================================================
def _nodata_mask(arr, nodata):
    """Return boolean mask True where pixel is valid (not nodata, finite)."""
    mask = np.isfinite(arr)
    if nodata is not None:
        mask &= ~np.isclose(
            arr.astype(np.float64), float(nodata), rtol=0, atol=1e-9
        )
    return mask


def _compute_normal(v0, v1, v2):
    """Unit normal of triangle. Each v is a (x, y, z) tuple."""
    ax, ay, az = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
    bx, by, bz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    return nx / length, ny / length, nz / length


def _fan_triangulate(pts):
    """
    Fan triangulation from first vertex.
    pts : list of (x, y) or (x, y, z)
    Returns list of (i0, i1, i2) index tuples.
    """
    if len(pts) < 3:
        return []
    return [(0, i, i + 1) for i in range(1, len(pts) - 1)]


def _ring_coords(ring):
    """OGR ring -> list of (x, y) tuples, closing point removed."""
    pts = [
        (ring.GetX(i), ring.GetY(i))
        for i in range(ring.GetPointCount())
    ]
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts = pts[:-1]
    return pts


def _sample_dem_at_xy(ds, gt, inv_gt, x, y, band, nodata):
    """
    Sample a GDAL band at world coordinates (x, y).
    Returns float value or None if outside / nodata.
    """
    px, py = gdal.ApplyGeoTransform(inv_gt, x, y)
    col, row = int(px), int(py)
    if col < 0 or col >= ds.RasterXSize or row < 0 or row >= ds.RasterYSize:
        return None
    val = band.ReadAsArray(col, row, 1, 1)
    if val is None:
        return None
    z = float(val[0, 0])
    if nodata is not None and abs(z - nodata) < 1e-3:
        return None
    return z


# =============================================================================
# OBJ / STL writers
# =============================================================================
def _write_obj(path, vertices, faces):
    """
    Write OBJ file.
    vertices : list of (x, y, z)
    faces    : list of (i0, i1, i2)  0-indexed
    """
    with open(path, "w", encoding="utf-8") as f:
        f.write("# GeoRaster3D OBJ export\n")
        for vx, vy, vz in vertices:
            f.write(f"v {vx:.4f} {vy:.4f} {vz:.4f}\n")
        f.write("g mesh\n")
        for i0, i1, i2 in faces:
            # OBJ is 1-indexed
            f.write(f"f {i0 + 1} {i1 + 1} {i2 + 1}\n")


def _write_stl(path, vertices, faces):
    """Write binary STL file."""
    hdr = b"GeoRaster3D STL"
    hdr = hdr + b" " * (80 - len(hdr))
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(faces)))
        for i0, i1, i2 in faces:
            v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
            nx, ny, nz = _compute_normal(v0, v1, v2)
            f.write(struct.pack("<3f", nx, ny, nz))
            for vx, vy, vz in (v0, v1, v2):
                f.write(struct.pack("<3f", float(vx), float(vy), float(vz)))
            f.write(struct.pack("<H", 0))


# =============================================================================
# Task runner helper
# =============================================================================
def _run_task(parent_widget, work_fn, on_done, on_error, label):
    """
    Submit work_fn as a QgsTask.
    Stores reference in parent_widget._active_task.
    """
    class _T(QgsTask):
        def __init__(self):
            super().__init__(label, QgsTask.CanCancel)
            self._res = None
            self._err = None

        def run(self):
            try:
                self._res = work_fn(self)
                return True
            except Exception as exc:
                self._err = str(exc)
                _log(f"{label}: {exc}", Qgis.Critical)
                return False

        def finished(self, success):
            parent_widget._active_task = None
            if success:
                on_done(self._res)
            else:
                on_error(self._err or "Erreur inconnue.")

    task = _T()
    parent_widget._active_task = task
    QgsApplication.taskManager().addTask(task)


# =============================================================================
# Shared UI helpers
# =============================================================================
def _scrolled(widget):
    """Wrap a widget in a QScrollArea."""
    sa = QScrollArea()
    sa.setWidget(widget)
    sa.setWidgetResizable(True)
    return sa


def _out_row(label_text, placeholder="Fichier de sortie..."):
    """Return (QHBoxLayout, QLineEdit) for a file output row."""
    row = QHBoxLayout()
    lbl = QLabel(label_text)
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    row.addWidget(lbl)
    row.addWidget(edit)
    return row, edit


def _raster_layers():
    """Return list of (name, id) for all raster layers in project."""
    return [
        (lyr.name(), lyr.id())
        for lyr in QgsProject.instance().mapLayers().values()
        if lyr.type() == lyr.RasterLayer
    ]


def _vector_layers(geom_types=None):
    """Return list of (name, id) for vector layers,
    optionally filtered by geometry type."""
    result = []
    for lyr in QgsProject.instance().mapLayers().values():
        if lyr.type() != lyr.VectorLayer:
            continue
        if geom_types and lyr.geometryType() not in geom_types:
            continue
        result.append((lyr.name(), lyr.id()))
    return result


# =============================================================================
# TAB 1 : DEM -> Mesh 3D (OBJ / STL)
# =============================================================================
class DemMeshTab(QWidget):
    """Export un raster DEM en mesh 3D OBJ et/ou STL."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self._active_task = None
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(8)

        # --- Couche DEM ---
        g1 = QGroupBox("Couche DEM")
        g1v = QVBoxLayout(g1)
        self.layer_cb = QComboBox()
        g1v.addWidget(QLabel("Raster DEM :"))
        g1v.addWidget(self.layer_cb)
        row_band = QHBoxLayout()
        row_band.addWidget(QLabel("Bande :"))
        self.band_sp = QSpinBox()
        self.band_sp.setRange(1, 99)
        row_band.addWidget(self.band_sp)
        row_band.addStretch()
        g1v.addLayout(row_band)
        btn_ref = QPushButton("Rafraichir couches")
        btn_ref.clicked.connect(self._refresh)
        g1v.addWidget(btn_ref)
        v.addWidget(g1)

        # --- Parametres ---
        g2 = QGroupBox("Parametres")
        g2v = QVBoxLayout(g2)

        row_z = QHBoxLayout()
        row_z.addWidget(QLabel("Facteur Z (exageration) :"))
        self.z_sp = QDoubleSpinBox()
        self.z_sp.setRange(0.001, 9999.0)
        self.z_sp.setValue(1.0)
        self.z_sp.setDecimals(3)
        row_z.addWidget(self.z_sp)
        g2v.addLayout(row_z)

        row_d = QHBoxLayout()
        row_d.addWidget(QLabel("Decimation (1=resolution complete) :"))
        self.dec_sp = QSpinBox()
        self.dec_sp.setRange(1, 200)
        self.dec_sp.setValue(1)
        row_d.addWidget(self.dec_sp)
        g2v.addLayout(row_d)

        v.addWidget(g2)

        # --- Format de sortie ---
        g3 = QGroupBox("Format de sortie")
        g3v = QVBoxLayout(g3)
        self.chk_obj = QCheckBox("OBJ (mesh universel)")
        self.chk_obj.setChecked(True)
        self.chk_stl = QCheckBox("STL binaire (impression 3D)")
        self.chk_stl.setChecked(True)
        g3v.addWidget(self.chk_obj)
        g3v.addWidget(self.chk_stl)

        row_dir = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Dossier de sortie...")
        btn_dir = QPushButton("...")
        btn_dir.setFixedWidth(32)
        btn_dir.clicked.connect(self._browse_dir)
        row_dir.addWidget(QLabel("Sortie :"))
        row_dir.addWidget(self.out_edit)
        row_dir.addWidget(btn_dir)
        g3v.addLayout(row_dir)
        v.addWidget(g3)

        self.btn_run = QPushButton("Exporter Mesh 3D")
        self.btn_run.clicked.connect(self._run)
        v.addWidget(self.btn_run)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(130)
        v.addWidget(self.log)
        v.addStretch()
        self._refresh()

    def _refresh(self):
        self.layer_cb.clear()
        for name, lid in _raster_layers():
            self.layer_cb.addItem(name, lid)

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier de sortie")
        if d:
            self.out_edit.setText(d)

    def _ui_log(self, msg):
        self.log.append(msg)

    def _run(self):
        if self._active_task:
            QMessageBox.warning(self, "En cours", "Une tache est deja active.")
            return
        lid = self.layer_cb.currentData()
        if not lid:
            QMessageBox.warning(self, "Erreur", "Aucune couche raster.")
            return
        out_dir = self.out_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(
                self, "Erreur", "Specifiez un dossier de sortie.")
            return
        if not self.chk_obj.isChecked() and not self.chk_stl.isChecked():
            QMessageBox.warning(
                self, "Erreur", "Selectionnez au moins un format.")
            return

        lyr = QgsProject.instance().mapLayer(lid)
        src_path = lyr.source()
        lyr_name = lyr.name().replace(" ", "_")
        z_scale = self.z_sp.value()
        decimate = self.dec_sp.value()
        band_idx = self.band_sp.value()
        do_obj = self.chk_obj.isChecked()
        do_stl = self.chk_stl.isChecked()

        self._ui_log("Lancement export mesh 3D...")
        self.btn_run.setEnabled(False)

        def work(task):
            ds = gdal.Open(src_path, gdal.GA_ReadOnly)
            if ds is None:
                raise RuntimeError(f"Impossible d'ouvrir : {src_path}")
            try:
                if band_idx < 1 or band_idx > ds.RasterCount:
                    raise ValueError(
                        f"Bande {band_idx} invalide (max={ds.RasterCount})."
                    )
                band = ds.GetRasterBand(band_idx)
                nodata = band.GetNoDataValue()
                arr = band.ReadAsArray().astype(np.float64)
                gt = ds.GetGeoTransform()
            finally:
                ds = None  # noqa: E501

            rows, cols = arr.shape
            dec = max(1, decimate)
            ri = np.linspace(0, rows - 1, max(2, rows // dec)).astype(int)
            ci = np.linspace(0, cols - 1, max(2, cols // dec)).astype(int)
            rd, cd = len(ri), len(ci)

            # Build vertex array + validity mask
            verts = []
            valid = np.zeros((rd, cd), dtype=bool)
            for r_i, r in enumerate(ri):
                for c_i, c in enumerate(ci):
                    z = arr[r, c]
                    ok = True
                    if nodata is not None and abs(z - nodata) < 1e-3:
                        ok = False
                    if not np.isfinite(z):
                        ok = False
                    x = gt[0] + c * gt[1]
                    y = gt[3] + r * gt[5]
                    verts.append((x, y, float(z) * z_scale if ok else 0.0))
                    valid[r_i, c_i] = ok

            # Build triangulated faces (skip cells with nodata corner)
            faces = []
            for r_i in range(rd - 1):
                for c_i in range(cd - 1):
                    v00 = r_i * cd + c_i
                    v01 = r_i * cd + c_i + 1
                    v10 = (r_i + 1) * cd + c_i
                    v11 = (r_i + 1) * cd + c_i + 1
                    corners_ok = (
                        valid[r_i, c_i]
                        and valid[r_i, c_i + 1]
                        and valid[r_i + 1, c_i]
                        and valid[r_i + 1, c_i + 1]
                    )
                    if corners_ok:
                        faces.append((v00, v10, v11))
                        faces.append((v00, v11, v01))

            written = []
            base = os.path.join(out_dir, lyr_name)
            if do_obj:
                obj_path = base + ".obj"
                _write_obj(obj_path, verts, faces)
                written.append(obj_path)
            if do_stl:
                stl_path = base + ".stl"
                _write_stl(stl_path, verts, faces)
                written.append(stl_path)

            return {
                "written": written,
                "n_verts": len(verts),
                "n_faces": len(faces),
            }

        def on_done(res):
            self.btn_run.setEnabled(True)
            self._ui_log(
                f"OK  {res['n_verts']} sommets, {res['n_faces']} faces."
            )
            for p in res["written"]:
                self._ui_log(f"  -> {p}")

        def on_error(msg):
            self.btn_run.setEnabled(True)
            self._ui_log(f"ERREUR : {msg}")
            QMessageBox.critical(self, "Erreur", msg)

        _run_task(self, work, on_done, on_error, "DEM Mesh Export")


# =============================================================================
# TAB 2 : Extrusion Vecteur (batiments 2D -> 3D OBJ)
# =============================================================================
class VectorExtrudeTab(QWidget):
    """Extrude des polygones 2D en batiments 3D (OBJ / Shapefile PolygonZ)."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self._active_task = None
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(8)

        # --- Couche vecteur ---
        g1 = QGroupBox("Couche polygones")
        g1v = QVBoxLayout(g1)
        self.layer_cb = QComboBox()
        g1v.addWidget(QLabel("Couche vecteur (polygones) :"))
        g1v.addWidget(self.layer_cb)
        btn_ref = QPushButton("Rafraichir couches")
        btn_ref.clicked.connect(self._refresh)
        g1v.addWidget(btn_ref)
        v.addWidget(g1)

        # --- Champs de hauteur ---
        g2 = QGroupBox("Parametres extrusion")
        g2v = QVBoxLayout(g2)

        g2v.addWidget(QLabel("Champ de hauteur (h en metres) :"))
        self.height_cb = QComboBox()
        g2v.addWidget(self.height_cb)

        row_base = QHBoxLayout()
        row_base.addWidget(QLabel("Elevation de base (m) :"))
        self.base_sp = QDoubleSpinBox()
        self.base_sp.setRange(-9999.0, 99999.0)
        self.base_sp.setValue(0.0)
        self.base_sp.setDecimals(2)
        row_base.addWidget(self.base_sp)
        g2v.addLayout(row_base)

        row_zs = QHBoxLayout()
        row_zs.addWidget(QLabel("Facteur Z :"))
        self.zs_sp = QDoubleSpinBox()
        self.zs_sp.setRange(0.001, 9999.0)
        self.zs_sp.setValue(1.0)
        self.zs_sp.setDecimals(3)
        row_zs.addWidget(self.zs_sp)
        g2v.addLayout(row_zs)

        v.addWidget(g2)

        # --- Format de sortie ---
        g3 = QGroupBox("Format de sortie")
        g3v = QVBoxLayout(g3)
        self.chk_obj = QCheckBox("OBJ 3D")
        self.chk_obj.setChecked(True)
        self.chk_shp = QCheckBox("Shapefile PolygonZ (murs)")
        self.chk_shp.setChecked(True)
        g3v.addWidget(self.chk_obj)
        g3v.addWidget(self.chk_shp)

        row_out = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Dossier de sortie...")
        btn_dir = QPushButton("...")
        btn_dir.setFixedWidth(32)
        btn_dir.clicked.connect(self._browse_dir)
        row_out.addWidget(QLabel("Sortie :"))
        row_out.addWidget(self.out_edit)
        row_out.addWidget(btn_dir)
        g3v.addLayout(row_out)
        v.addWidget(g3)

        self.btn_run = QPushButton("Extruder polygones")
        self.btn_run.clicked.connect(self._run)
        v.addWidget(self.btn_run)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(130)
        v.addWidget(self.log)
        v.addStretch()
        self._refresh()

    def _refresh(self):
        self.layer_cb.clear()
        self.height_cb.clear()
        for name, lid in _vector_layers([QgsWkbTypes.PolygonGeometry]):
            self.layer_cb.addItem(name, lid)
        self._refresh_fields()
        self.layer_cb.currentIndexChanged.connect(self._refresh_fields)

    def _refresh_fields(self):
        self.height_cb.clear()
        lid = self.layer_cb.currentData()
        if not lid:
            return
        lyr = QgsProject.instance().mapLayer(lid)
        if not lyr:
            return
        for field in lyr.fields():
            if field.type() in (
                QVariant.Int, QVariant.LongLong,
                QVariant.Double, QVariant.UInt
            ):
                self.height_cb.addItem(field.name())

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier de sortie")
        if d:
            self.out_edit.setText(d)

    def _ui_log(self, msg):
        self.log.append(msg)

    def _run(self):
        if self._active_task:
            QMessageBox.warning(self, "En cours", "Une tache est deja active.")
            return
        lid = self.layer_cb.currentData()
        if not lid:
            QMessageBox.warning(self, "Erreur", "Aucune couche polygone.")
            return
        height_field = self.height_cb.currentText()
        if not height_field:
            QMessageBox.warning(
                self, "Erreur", "Aucun champ de hauteur numeric.")
            return
        out_dir = self.out_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(
                self, "Erreur", "Specifiez un dossier de sortie.")
            return

        lyr = QgsProject.instance().mapLayer(lid)
        src_path = lyr.source()
        lyr_name = lyr.name().replace(" ", "_")
        base_elev = self.base_sp.value()
        z_scale = self.zs_sp.value()
        do_obj = self.chk_obj.isChecked()
        do_shp = self.chk_shp.isChecked()

        self._ui_log("Lancement extrusion 3D...")
        self.btn_run.setEnabled(False)

        def work(task):
            ds_ogr = ogr.Open(src_path)
            if ds_ogr is None:
                raise RuntimeError(f"Impossible d'ouvrir : {src_path}")

            try:
                lyr_ogr = ds_ogr.GetLayer()
                srs = lyr_ogr.GetSpatialRef()

                all_verts = []
                all_faces = []
                walls_geoms = []
                n_feat = 0

                for feat in lyr_ogr:
                    geom = feat.GetGeometryRef()
                    if geom is None:
                        continue
                    h_raw = feat.GetField(height_field)
                    if h_raw is None:
                        continue
                    h = float(h_raw) * z_scale
                    z_bot = base_elev
                    z_top = base_elev + h

                    # Process exterior ring
                    ring = geom.GetGeometryRef(0)
                    if ring is None:
                        continue
                    ring_pts = _ring_coords(ring)
                    n = len(ring_pts)
                    if n < 3:
                        continue

                    offset = len(all_verts)

                    # Bottom ring vertices
                    for (rx, ry) in ring_pts:
                        all_verts.append((rx, ry, z_bot))
                    # Top ring vertices
                    for (rx, ry) in ring_pts:
                        all_verts.append((rx, ry, z_top))

                    # Wall faces (each edge = quad = 2 triangles)
                    for i in range(n):
                        j = (i + 1) % n
                        b0 = offset + i
                        b1 = offset + j
                        t0 = offset + n + i
                        t1 = offset + n + j
                        all_faces.append((b0, b1, t1))
                        all_faces.append((b0, t1, t0))

                    # Roof: fan triangulation of top ring
                    for tri in _fan_triangulate(ring_pts):
                        i0, i1, i2 = tri
                        all_faces.append((
                            offset + n + i0,
                            offset + n + i1,
                            offset + n + i2,
                        ))

                    # Floor
                    for tri in _fan_triangulate(ring_pts):
                        i0, i1, i2 = tri
                        all_faces.append((
                            offset + i0,
                            offset + i2,
                            offset + i1,  # reversed for downward normal
                        ))

                    # For shapefile: store wall rectangles as PolygonZ
                    for i in range(n):
                        j = (i + 1) % n
                        x0, y0 = ring_pts[i]
                        x1, y1 = ring_pts[j]
                        wkt = (
                            f"POLYGON Z (("
                            f"{x0} {y0} {z_bot}, "
                            f"{x1} {y1} {z_bot}, "
                            f"{x1} {y1} {z_top}, "
                            f"{x0} {y0} {z_top}, "
                            f"{x0} {y0} {z_bot}))"
                        )
                        walls_geoms.append((wkt, float(h), float(h_raw)))

                    n_feat += 1
            finally:
                ds_ogr = None

            base = os.path.join(out_dir, lyr_name + "_3D")
            written = []

            if do_obj:
                obj_path = base + ".obj"
                _write_obj(obj_path, all_verts, all_faces)
                written.append(obj_path)

            if do_shp and walls_geoms:
                shp_path = base + "_murs.shp"
                drv = ogr.GetDriverByName("ESRI Shapefile")
                if os.path.exists(shp_path):
                    drv.DeleteDataSource(shp_path)
                ds_out = drv.CreateDataSource(shp_path)
                try:
                    out_lyr = ds_out.CreateLayer(
                        "murs", srs=srs,
                        geom_type=ogr.wkbPolygon25D
                    )
                    out_lyr.CreateField(
                        ogr.FieldDefn("hauteur_m", ogr.OFTReal)
                    )
                    out_lyr.CreateField(
                        ogr.FieldDefn("h_brut", ogr.OFTReal)
                    )
                    for wkt, h_m, h_b in walls_geoms:
                        feat_out = ogr.Feature(out_lyr.GetLayerDefn())
                        feat_out.SetGeometry(ogr.CreateGeometryFromWkt(wkt))
                        feat_out.SetField("hauteur_m", h_m)
                        feat_out.SetField("h_brut", h_b)
                        out_lyr.CreateFeature(feat_out)
                finally:
                    ds_out = None
                written.append(shp_path)

            return {
                "n_feat": n_feat,
                "n_verts": len(all_verts),
                "n_faces": len(all_faces),
                "written": written,
            }

        def on_done(res):
            self.btn_run.setEnabled(True)
            self._ui_log(
                f"OK  {res['n_feat']} polygones, "
                f"{res['n_verts']} sommets, "
                f"{res['n_faces']} faces."
            )
            for p in res["written"]:
                self._ui_log(f"  -> {p}")

        def on_error(msg):
            self.btn_run.setEnabled(True)
            self._ui_log(f"ERREUR : {msg}")
            QMessageBox.critical(self, "Erreur", msg)

        _run_task(self, work, on_done, on_error, "Extrusion Vecteur 3D")


# =============================================================================
# TAB 3 : Profil altimetrique (ligne + DEM)
# =============================================================================
class ElevProfileTab(QWidget):
    """Extrait un profil altimetrique le long d'une ligne sur un DEM."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self._active_task = None
        self._profile_data = None
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(8)

        # --- Couches ---
        g1 = QGroupBox("Donnees d'entree")
        g1v = QVBoxLayout(g1)
        g1v.addWidget(QLabel("Couche ligne :"))
        self.line_cb = QComboBox()
        g1v.addWidget(self.line_cb)
        g1v.addWidget(QLabel("Raster DEM :"))
        self.dem_cb = QComboBox()
        g1v.addWidget(self.dem_cb)
        row_band = QHBoxLayout()
        row_band.addWidget(QLabel("Bande DEM :"))
        self.band_sp = QSpinBox()
        self.band_sp.setRange(1, 99)
        row_band.addWidget(self.band_sp)
        row_band.addStretch()
        g1v.addLayout(row_band)
        btn_ref = QPushButton("Rafraichir couches")
        btn_ref.clicked.connect(self._refresh)
        g1v.addWidget(btn_ref)
        v.addWidget(g1)

        # --- Parametres ---
        g2 = QGroupBox("Parametres echantillonnage")
        g2v = QVBoxLayout(g2)
        row_ivl = QHBoxLayout()
        row_ivl.addWidget(QLabel("Intervalle (unites carte) :"))
        self.ivl_sp = QDoubleSpinBox()
        self.ivl_sp.setRange(0.1, 100000.0)
        self.ivl_sp.setValue(10.0)
        self.ivl_sp.setDecimals(2)
        row_ivl.addWidget(self.ivl_sp)
        g2v.addLayout(row_ivl)
        v.addWidget(g2)

        # --- Sortie ---
        g3 = QGroupBox("Sorties")
        g3v = QVBoxLayout(g3)
        self.chk_csv = QCheckBox("CSV (distance, X, Y, Z)")
        self.chk_csv.setChecked(True)
        self.chk_shp = QCheckBox("Shapefile PointZ")
        self.chk_shp.setChecked(True)
        self.chk_plot = QCheckBox("Graphique profil")
        self.chk_plot.setChecked(True)
        g3v.addWidget(self.chk_csv)
        g3v.addWidget(self.chk_shp)
        g3v.addWidget(self.chk_plot)

        row_out = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Dossier de sortie...")
        btn_dir = QPushButton("...")
        btn_dir.setFixedWidth(32)
        btn_dir.clicked.connect(self._browse_dir)
        row_out.addWidget(QLabel("Sortie :"))
        row_out.addWidget(self.out_edit)
        row_out.addWidget(btn_dir)
        g3v.addLayout(row_out)
        v.addWidget(g3)

        self.btn_run = QPushButton("Extraire profil")
        self.btn_run.clicked.connect(self._run)
        v.addWidget(self.btn_run)

        # Chart placeholder
        self.chart_area = QWidget()
        self.chart_area.setMinimumHeight(180)
        self.chart_layout = QVBoxLayout(self.chart_area)
        self.chart_label = QLabel("Le profil s'affichera ici apres le calcul.")
        self.chart_label.setAlignment(Qt.AlignCenter)
        self.chart_layout.addWidget(self.chart_label)
        v.addWidget(self.chart_area)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(100)
        v.addWidget(self.log)
        v.addStretch()
        self._refresh()

    def _refresh(self):
        self.line_cb.clear()
        self.dem_cb.clear()
        for name, lid in _vector_layers([QgsWkbTypes.LineGeometry]):
            self.line_cb.addItem(name, lid)
        for name, lid in _raster_layers():
            self.dem_cb.addItem(name, lid)

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier de sortie")
        if d:
            self.out_edit.setText(d)

    def _ui_log(self, msg):
        self.log.append(msg)

    def _show_chart(self, profile):
        """Display elevation profile chart using matplotlib if available."""
        # Clear previous chart
        for i in reversed(range(self.chart_layout.count())):
            w = self.chart_layout.itemAt(i).widget()
            if w:
                self.chart_layout.removeWidget(w)
                w.setParent(None)

        dists = [p[0] for p in profile]
        elevs = [p[3] for p in profile]

        if HAS_MPL:
            fig = Figure(figsize=(6, 2.5), dpi=90)
            ax = fig.add_subplot(111)
            ax.plot(dists, elevs, "b-", linewidth=1.2)
            ax.fill_between(dists, elevs, min(elevs), alpha=0.25, color="blue")
            ax.set_xlabel("Distance (m)")
            ax.set_ylabel("Elevation (m)")
            ax.set_title("Profil altimetrique")
            ax.grid(True, alpha=0.4)
            fig.tight_layout()
            canvas = FigureCanvasQTAgg(fig)
            self.chart_layout.addWidget(canvas)
        else:
            self.chart_label.setText(
                f"matplotlib non disponible.\n"
                f"Profil : {len(dists)} points, "
                f"Z [{min(elevs):.1f} - {max(elevs):.1f}] m"
            )
            self.chart_layout.addWidget(self.chart_label)

    def _run(self):
        if self._active_task:
            QMessageBox.warning(self, "En cours", "Une tache est deja active.")
            return
        lid_line = self.line_cb.currentData()
        lid_dem = self.dem_cb.currentData()
        if not lid_line or not lid_dem:
            QMessageBox.warning(
                self, "Erreur", "Selectionnez les deux couches.")
            return
        out_dir = self.out_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(
                self, "Erreur", "Specifiez un dossier de sortie.")
            return

        lyr_line = QgsProject.instance().mapLayer(lid_line)
        lyr_dem = QgsProject.instance().mapLayer(lid_dem)
        line_path = lyr_line.source()
        dem_path = lyr_dem.source()
        interval = self.ivl_sp.value()
        band_idx = self.band_sp.value()
        do_csv = self.chk_csv.isChecked()
        do_shp = self.chk_shp.isChecked()
        do_plot = self.chk_plot.isChecked()
        base_name = (lyr_line.name() + "_profil").replace(" ", "_")
        base = os.path.join(out_dir, base_name)

        self._ui_log("Extraction du profil altimetrique...")
        self.btn_run.setEnabled(False)

        def work(task):
            # Open line layer
            ds_v = ogr.Open(line_path)
            if ds_v is None:
                raise RuntimeError(f"Impossible d'ouvrir : {line_path}")
            try:
                lyr_ogr = ds_v.GetLayer()
                feat = lyr_ogr.GetNextFeature()
                if feat is None:
                    raise RuntimeError("Aucune feature dans la couche ligne.")
                geom_line = feat.GetGeometryRef()
                if geom_line is None:
                    raise RuntimeError("Geometrie nulle.")
                total_len = geom_line.Length()
                # Collect sample distances
                n_pts = max(2, int(total_len / interval) + 1)
                distances = [i * interval for i in range(n_pts)]
                if distances[-1] > total_len:
                    distances[-1] = total_len
                # Sample XY along line at each distance
                xy_pts = []
                for d in distances:
                    pt_geom = geom_line.Value(d)
                    if pt_geom is None:
                        continue
                    xy_pts.append((d, pt_geom.GetX(), pt_geom.GetY()))
            finally:
                ds_v = None

            # Open DEM and sample Z at each point
            ds_dem = gdal.Open(dem_path, gdal.GA_ReadOnly)
            if ds_dem is None:
                raise RuntimeError(f"Impossible d'ouvrir DEM : {dem_path}")
            try:
                if band_idx < 1 or band_idx > ds_dem.RasterCount:
                    raise ValueError(
                        f"Bande {band_idx} invalide "
                        f"(max={ds_dem.RasterCount})."
                    )
                dem_band = ds_dem.GetRasterBand(band_idx)
                nodata = dem_band.GetNoDataValue()
                gt = ds_dem.GetGeoTransform()
                inv_gt = gdal.InvGeoTransform(gt)
                profile = []
                for (d, x, y) in xy_pts:
                    z = _sample_dem_at_xy(
                        ds_dem, gt, inv_gt, x, y, dem_band, nodata
                    )
                    if z is not None:
                        profile.append((d, x, y, z))
            finally:
                ds_dem = None

            if not profile:
                raise RuntimeError(
                    "Aucun point echantillonne. "
                    "Verifiez la projection et l'emprise des couches."
                )

            written = []

            if do_csv:
                csv_path = base + ".csv"
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["distance_m", "x", "y", "z_m"])
                    for row in profile:
                        writer.writerow([f"{v:.4f}" for v in row])
                written.append(csv_path)

            if do_shp:
                shp_path = base + ".shp"
                drv = ogr.GetDriverByName("ESRI Shapefile")
                if os.path.exists(shp_path):
                    drv.DeleteDataSource(shp_path)
                ds_shp = drv.CreateDataSource(shp_path)
                try:
                    shp_lyr = ds_shp.CreateLayer(
                        "profil", geom_type=ogr.wkbPoint25D
                    )
                    shp_lyr.CreateField(
                        ogr.FieldDefn("dist_m", ogr.OFTReal)
                    )
                    shp_lyr.CreateField(
                        ogr.FieldDefn("z_m", ogr.OFTReal)
                    )
                    defn = shp_lyr.GetLayerDefn()
                    for (d, x, y, z) in profile:
                        feat_out = ogr.Feature(defn)
                        pt = ogr.Geometry(ogr.wkbPoint25D)
                        pt.AddPoint(x, y, z)
                        feat_out.SetGeometry(pt)
                        feat_out.SetField("dist_m", d)
                        feat_out.SetField("z_m", z)
                        shp_lyr.CreateFeature(feat_out)
                finally:
                    ds_shp = None
                written.append(shp_path)

            return {"profile": profile, "written": written}

        def on_done(res):
            self.btn_run.setEnabled(True)
            profile = res["profile"]
            self._ui_log(f"OK  {len(profile)} points extraits.")
            for p in res["written"]:
                self._ui_log(f"  -> {p}")
            if do_plot and profile:
                self._show_chart(profile)

        def on_error(msg):
            self.btn_run.setEnabled(True)
            self._ui_log(f"ERREUR : {msg}")
            QMessageBox.critical(self, "Erreur", msg)

        _run_task(self, work, on_done, on_error, "Profil Altimetrique")


# =============================================================================
# TAB 4 : Nuage de points LAS/LAZ
# =============================================================================
class PointCloudTab(QWidget):
    """Lecture, statistiques et filtrage de nuages de points LAS/LAZ."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self._active_task = None
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(8)

        if not HAS_LASPY:
            warn = QLabel(
                "AVERTISSEMENT : laspy non installe.\n"
                "Commande : pip install laspy[lazrs]\n"
                "Redemarrez QGIS apres installation."
            )
            warn.setStyleSheet("color: orange; font-weight: bold;")
            warn.setWordWrap(True)
            v.addWidget(warn)

        # --- Fichier LAS/LAZ ---
        g1 = QGroupBox("Fichier LAS/LAZ")
        g1v = QVBoxLayout(g1)
        row_f = QHBoxLayout()
        self.file_edit = QLineEdit()
        self.file_edit.setPlaceholderText(
            "Chemin vers fichier .las ou .laz...")
        btn_f = QPushButton("...")
        btn_f.setFixedWidth(32)
        btn_f.clicked.connect(self._browse_file)
        row_f.addWidget(self.file_edit)
        row_f.addWidget(btn_f)
        g1v.addLayout(row_f)
        btn_load = QPushButton("Charger et afficher statistiques")
        btn_load.clicked.connect(self._load_stats)
        g1v.addWidget(btn_load)
        v.addWidget(g1)

        # --- Stats ---
        self.stats_txt = QTextEdit()
        self.stats_txt.setReadOnly(True)
        self.stats_txt.setMaximumHeight(160)
        self.stats_txt.setPlaceholderText("Statistiques du nuage de points...")
        v.addWidget(self.stats_txt)

        # --- Filtres ---
        g2 = QGroupBox("Filtres")
        g2v = QVBoxLayout(g2)

        row_z = QHBoxLayout()
        row_z.addWidget(QLabel("Z min :"))
        self.z_min_sp = QDoubleSpinBox()
        self.z_min_sp.setRange(-9999.0, 99999.0)
        self.z_min_sp.setValue(-9999.0)
        self.z_min_sp.setDecimals(2)
        row_z.addWidget(self.z_min_sp)
        row_z.addWidget(QLabel("Z max :"))
        self.z_max_sp = QDoubleSpinBox()
        self.z_max_sp.setRange(-9999.0, 99999.0)
        self.z_max_sp.setValue(99999.0)
        self.z_max_sp.setDecimals(2)
        row_z.addWidget(self.z_max_sp)
        g2v.addLayout(row_z)

        row_i = QHBoxLayout()
        row_i.addWidget(QLabel("Intensite min :"))
        self.i_min_sp = QSpinBox()
        self.i_min_sp.setRange(0, 65535)
        self.i_min_sp.setValue(0)
        row_i.addWidget(self.i_min_sp)
        row_i.addWidget(QLabel("Intensite max :"))
        self.i_max_sp = QSpinBox()
        self.i_max_sp.setRange(0, 65535)
        self.i_max_sp.setValue(65535)
        row_i.addWidget(self.i_max_sp)
        g2v.addLayout(row_i)

        row_cls = QHBoxLayout()
        row_cls.addWidget(QLabel("Classes (ex: 1,2,6) vide=toutes :"))
        self.cls_edit = QLineEdit()
        self.cls_edit.setPlaceholderText("1,2,6")
        row_cls.addWidget(self.cls_edit)
        g2v.addLayout(row_cls)

        v.addWidget(g2)

        # --- Sortie ---
        g3 = QGroupBox("Sortie")
        g3v = QVBoxLayout(g3)
        self.chk_las_out = QCheckBox("LAS filtre")
        self.chk_las_out.setChecked(True)
        self.chk_csv_out = QCheckBox(
            "CSV (X, Y, Z, Intensite, Classification)")
        self.chk_csv_out.setChecked(True)
        g3v.addWidget(self.chk_las_out)
        g3v.addWidget(self.chk_csv_out)

        row_out = QHBoxLayout()
        self.out_edit = QLineEdit()
        self.out_edit.setPlaceholderText("Dossier de sortie...")
        btn_dir = QPushButton("...")
        btn_dir.setFixedWidth(32)
        btn_dir.clicked.connect(self._browse_dir)
        row_out.addWidget(QLabel("Sortie :"))
        row_out.addWidget(self.out_edit)
        row_out.addWidget(btn_dir)
        g3v.addLayout(row_out)
        v.addWidget(g3)

        self.btn_run = QPushButton("Filtrer nuage de points")
        self.btn_run.clicked.connect(self._run_filter)
        v.addWidget(self.btn_run)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(100)
        v.addWidget(self.log)
        v.addStretch()

    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Fichier LAS/LAZ", "",
            "LAS/LAZ (*.las *.laz);;Tous (*.*)"
        )
        if path:
            self.file_edit.setText(path)

    def _browse_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Dossier de sortie")
        if d:
            self.out_edit.setText(d)

    def _ui_log(self, msg):
        self.log.append(msg)

    def _load_stats(self):
        if not HAS_LASPY:
            QMessageBox.warning(
                self, "Dependance",
                "laspy n'est pas installe.\npip install laspy[lazrs]"
            )
            return
        path = self.file_edit.text().strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Erreur", "Fichier introuvable.")
            return

        self.stats_txt.clear()
        self.stats_txt.append("Chargement en cours...")

        def work(task):
            las = laspy.read(path)
            x = np.array(las.x)
            y = np.array(las.y)
            z = np.array(las.z)
            try:
                intensity = np.array(las.intensity)
            except Exception:
                intensity = np.zeros(len(x), dtype=np.uint16)
            try:
                classification = np.array(las.classification)
            except Exception:
                classification = np.zeros(len(x), dtype=np.uint8)

            cls_counts = {}
            for c in classification:
                cls_counts[int(c)] = cls_counts.get(int(c), 0) + 1

            return {
                "n": len(x),
                "x_range": (float(x.min()), float(x.max())),
                "y_range": (float(y.min()), float(y.max())),
                "z_min": float(z.min()),
                "z_max": float(z.max()),
                "z_mean": float(z.mean()),
                "z_std": float(z.std()),
                "i_min": int(intensity.min()),
                "i_max": int(intensity.max()),
                "i_mean": float(intensity.mean()),
                "cls_counts": dict(
                    sorted(cls_counts.items())
                ),
                "version": str(las.header.version),
                "point_format": int(las.header.point_format.id),
            }

        def on_done(res):
            cls_txt = ", ".join(
                f"cls{k}:{v}" for k, v in res["cls_counts"].items()
            )
            self.stats_txt.setText(
                f"=== Statistiques nuage de points ===\n"
                f"LAS version     : {res['version']}  "
                f"Format point    : {res['point_format']}\n"
                f"Nb points       : {res['n']:,}\n"
                f"X               : [{res['x_range'][0]:.2f}, "
                f"{res['x_range'][1]:.2f}]\n"
                f"Y               : [{res['y_range'][0]:.2f}, "
                f"{res['y_range'][1]:.2f}]\n"
                f"Z min/max       : {res['z_min']:.3f} / {res['z_max']:.3f}\n"
                f"Z moy / std     : {res['z_mean']:.3f} / {res['z_std']:.3f}\n"
                f"Intensite       : [{res['i_min']}, {res['i_max']}] "
                f"moy={res['i_mean']:.1f}\n"
                f"Classifications : {cls_txt}\n"
            )

        def on_error(msg):
            self.stats_txt.setText(f"ERREUR : {msg}")

        _run_task(self, work, on_done, on_error, "LAS Stats")

    def _run_filter(self):
        if not HAS_LASPY:
            QMessageBox.warning(
                self, "Dependance",
                "laspy n'est pas installe.\npip install laspy[lazrs]"
            )
            return
        if self._active_task:
            QMessageBox.warning(self, "En cours", "Une tache est deja active.")
            return
        path = self.file_edit.text().strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "Erreur", "Fichier LAS/LAZ introuvable.")
            return
        out_dir = self.out_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(
                self, "Erreur", "Specifiez un dossier de sortie.")
            return

        z_min = self.z_min_sp.value()
        z_max = self.z_max_sp.value()
        i_min = self.i_min_sp.value()
        i_max = self.i_max_sp.value()
        cls_txt = self.cls_edit.text().strip()
        cls_filter = None
        if cls_txt:
            try:
                cls_filter = [int(c.strip()) for c in cls_txt.split(",")]
            except ValueError:
                QMessageBox.warning(
                    self, "Erreur",
                    "Classes invalides. Format attendu : 1,2,6"
                )
                return

        do_las = self.chk_las_out.isChecked()
        do_csv = self.chk_csv_out.isChecked()
        base_name = os.path.splitext(os.path.basename(path))[0] + "_filtre"
        base = os.path.join(out_dir, base_name)

        self._ui_log("Filtrage du nuage de points...")
        self.btn_run.setEnabled(False)

        def work(task):
            las = laspy.read(path)
            x = np.array(las.x)
            y = np.array(las.y)
            z = np.array(las.z)
            try:
                intensity = np.array(las.intensity)
            except Exception:
                intensity = np.zeros(len(x), dtype=np.uint16)
            try:
                classification = np.array(las.classification)
            except Exception:
                classification = np.zeros(len(x), dtype=np.uint8)

            mask = (z >= z_min) & (z <= z_max)
            mask &= (intensity >= i_min) & (intensity <= i_max)
            if cls_filter:
                cls_mask = np.zeros(len(x), dtype=bool)
                for c in cls_filter:
                    cls_mask |= (classification == c)
                mask &= cls_mask

            n_filtered = int(mask.sum())
            written = []

            if do_las:
                las_out = las[mask]
                las_path = base + ".las"
                las_out.write(las_path)
                written.append(las_path)

            if do_csv:
                csv_path = base + ".csv"
                with open(csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ["X", "Y", "Z", "Intensite", "Classification"])
                    xs = x[mask]
                    ys = y[mask]
                    zs = z[mask]
                    ints = intensity[mask]
                    cls_arr = classification[mask]
                    for i in range(n_filtered):
                        writer.writerow([
                            f"{xs[i]:.3f}", f"{ys[i]:.3f}", f"{zs[i]:.3f}",
                            int(ints[i]), int(cls_arr[i])
                        ])
                written.append(csv_path)

            return {
                "n_total": len(x),
                "n_filtered": n_filtered,
                "written": written,
            }

        def on_done(res):
            self.btn_run.setEnabled(True)
            self._ui_log(
                f"OK  {res['n_filtered']:,} / "
                f"{res['n_total']:,} points conserves."
            )
            for p in res["written"]:
                self._ui_log(f"  -> {p}")

        def on_error(msg):
            self.btn_run.setEnabled(True)
            self._ui_log(f"ERREUR : {msg}")
            QMessageBox.critical(self, "Erreur", msg)

        _run_task(self, work, on_done, on_error, "Filtrage LAS")


# =============================================================================
# TAB 5 : Scene 3D QGIS
# =============================================================================
class Scene3DTab(QWidget):
    """Configuration et lancement de la scene 3D native QGIS."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self._active_task = None
        self._canvas3d = None
        self._build_ui()

    def _build_ui(self):
        v = QVBoxLayout(self)
        v.setSpacing(8)

        if not HAS_3D:
            warn = QLabel(
                "Le module 3D de QGIS (qgis._3d) n'est pas disponible.\n"
                "Verifiez que QGIS est installe avec le support 3D active\n"
                "et que la version est >= 3.16.\n\n"
                "Alternative : Menu Vue > Nouvelle vue de carte 3D."
            )
            warn.setStyleSheet("color: orange; font-weight: bold;")
            warn.setWordWrap(True)
            v.addWidget(warn)
        else:
            v.addWidget(QLabel("Module 3D QGIS detecte."))

        # --- Terrain ---
        g1 = QGroupBox("Terrain (DEM)")
        g1v = QVBoxLayout(g1)
        self.dem_cb = QComboBox()
        g1v.addWidget(QLabel("Couche DEM pour le terrain :"))
        g1v.addWidget(self.dem_cb)
        row_res = QHBoxLayout()
        row_res.addWidget(QLabel("Resolution mesh terrain :"))
        self.res_sp = QSpinBox()
        self.res_sp.setRange(4, 512)
        self.res_sp.setValue(16)
        row_res.addWidget(self.res_sp)
        row_res.addStretch()
        g1v.addLayout(row_res)
        row_zs = QHBoxLayout()
        row_zs.addWidget(QLabel("Facteur Z (exageration verticale) :"))
        self.zs_sp = QDoubleSpinBox()
        self.zs_sp.setRange(0.001, 999.0)
        self.zs_sp.setValue(1.0)
        self.zs_sp.setDecimals(2)
        row_zs.addWidget(self.zs_sp)
        g1v.addLayout(row_zs)
        btn_ref = QPushButton("Rafraichir couches")
        btn_ref.clicked.connect(self._refresh)
        g1v.addWidget(btn_ref)
        v.addWidget(g1)

        # --- Camera ---
        g2 = QGroupBox("Camera")
        g2v = QVBoxLayout(g2)
        row_pitch = QHBoxLayout()
        row_pitch.addWidget(QLabel("Inclinaison (deg) :"))
        self.pitch_sl = QSlider(Qt.Horizontal)
        self.pitch_sl.setRange(-90, 0)
        self.pitch_sl.setValue(-45)
        self.pitch_lbl = QLabel("-45")
        self.pitch_sl.valueChanged.connect(
            lambda v: self.pitch_lbl.setText(str(v))
        )
        row_pitch.addWidget(self.pitch_sl)
        row_pitch.addWidget(self.pitch_lbl)
        g2v.addLayout(row_pitch)

        row_head = QHBoxLayout()
        row_head.addWidget(QLabel("Orientation (deg) :"))
        self.head_sl = QSlider(Qt.Horizontal)
        self.head_sl.setRange(0, 360)
        self.head_sl.setValue(0)
        self.head_lbl = QLabel("0")
        self.head_sl.valueChanged.connect(
            lambda v: self.head_lbl.setText(str(v))
        )
        row_head.addWidget(self.head_sl)
        row_head.addWidget(self.head_lbl)
        g2v.addLayout(row_head)

        row_dist = QHBoxLayout()
        row_dist.addWidget(QLabel("Distance (m) :"))
        self.dist_sp = QDoubleSpinBox()
        self.dist_sp.setRange(1.0, 9999999.0)
        self.dist_sp.setValue(1000.0)
        self.dist_sp.setDecimals(1)
        row_dist.addWidget(self.dist_sp)
        g2v.addLayout(row_dist)
        v.addWidget(g2)

        # --- Eclairage ---
        g3 = QGroupBox("Eclairage")
        g3v = QVBoxLayout(g3)
        row_az = QHBoxLayout()
        row_az.addWidget(QLabel("Azimut solaire (deg) :"))
        self.az_sl = QSlider(Qt.Horizontal)
        self.az_sl.setRange(0, 360)
        self.az_sl.setValue(315)
        self.az_lbl = QLabel("315")
        self.az_sl.valueChanged.connect(
            lambda v: self.az_lbl.setText(str(v))
        )
        row_az.addWidget(self.az_sl)
        row_az.addWidget(self.az_lbl)
        g3v.addLayout(row_az)

        row_alt = QHBoxLayout()
        row_alt.addWidget(QLabel("Altitude solaire (deg) :"))
        self.alt_sl = QSlider(Qt.Horizontal)
        self.alt_sl.setRange(0, 90)
        self.alt_sl.setValue(45)
        self.alt_lbl = QLabel("45")
        self.alt_sl.valueChanged.connect(
            lambda v: self.alt_lbl.setText(str(v))
        )
        row_alt.addWidget(self.alt_sl)
        row_alt.addWidget(self.alt_lbl)
        g3v.addLayout(row_alt)
        v.addWidget(g3)

        # --- Actions ---
        g4 = QGroupBox("Actions")
        g4v = QVBoxLayout(g4)
        btn_open = QPushButton("Ouvrir Scene 3D")
        btn_open.clicked.connect(self._open_scene)
        g4v.addWidget(btn_open)

        btn_menu = QPushButton(
            "Ouvrir via menu QGIS (Vue > Nouvelle vue 3D)"
        )
        btn_menu.clicked.connect(self._open_via_menu)
        g4v.addWidget(btn_menu)
        v.addWidget(g4)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(120)
        v.addWidget(self.log)
        v.addStretch()
        self._refresh()

    def _refresh(self):
        self.dem_cb.clear()
        for name, lid in _raster_layers():
            self.dem_cb.addItem(name, lid)

    def _ui_log(self, msg):
        self.log.append(msg)

    def _open_scene(self):
        if not HAS_3D:
            QMessageBox.warning(
                self, "Module 3D absent",
                "qgis._3d non disponible.\n"
                "Utilisez : Vue > Nouvelle vue de carte 3D."
            )
            return

        lid = self.dem_cb.currentData()
        if not lid:
            QMessageBox.warning(
                self, "Erreur", "Selectionnez un raster DEM."
            )
            return

        try:
            lyr = QgsProject.instance().mapLayer(lid)

            map_settings = Qgs3DMapSettings()
            map_settings.setCrs(QgsProject.instance().crs())
            map_settings.setBackgroundColor(QColor(135, 206, 235))

            terrain = QgsDemTerrainSettings()
            terrain.setLayer(lyr)
            terrain.setResolution(self.res_sp.value())
            terrain.setSkirtHeight(0.0)
            terrain.setVerticalScale(self.zs_sp.value())
            map_settings.setTerrainSettings(terrain)

            self._canvas3d = Qgs3DMapCanvas()
            self._canvas3d.setWindowTitle(
                f"GeoRaster3D — {lyr.name()}"
            )
            self._canvas3d.setRootGroup(
                QgsProject.instance().layerTreeRoot()
            )
            self._canvas3d.setMap(map_settings)
            self._canvas3d.resize(900, 650)
            self._canvas3d.show()

            self._ui_log(
                f"Scene 3D ouverte : terrain={lyr.name()}, "
                f"res={self.res_sp.value()}, "
                f"z_scale={self.zs_sp.value()}"
            )
        except Exception as exc:
            self._ui_log(f"ERREUR scene 3D : {exc}")
            QMessageBox.critical(self, "Erreur 3D", str(exc))

    def _open_via_menu(self):
        """Trigger QGIS built-in 3D map view via menu action."""
        try:
            mw = self.iface.mainWindow()
            for action in mw.findChildren(QAction):
                if "3d" in action.text().lower() or "3D" in action.text():
                    action.trigger()
                    self._ui_log(
                        f"Action declenchee : {action.text()}"
                    )
                    return
            self._ui_log(
                "Action 3D non trouvee. "
                "Ouvrez manuellement : Vue > Nouvelle vue de carte 3D."
            )
        except Exception as exc:
            self._ui_log(f"ERREUR : {exc}")


# =============================================================================
# Main Dialog
# =============================================================================
class MainDialog3D(QDialog):
    """Fenetre principale de GeoRaster3D."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.setWindowTitle("GeoRaster3D v1.0.0")
        self.resize(640, 720)

        layout = QVBoxLayout(self)
        tabs = QTabWidget()

        self._dem_tab = DemMeshTab(iface)
        self._ext_tab = VectorExtrudeTab(iface)
        self._prf_tab = ElevProfileTab(iface)
        self._las_tab = PointCloudTab(iface)
        self._s3d_tab = Scene3DTab(iface)

        tabs.addTab(_scrolled(self._dem_tab), "DEM -> Mesh 3D")
        tabs.addTab(_scrolled(self._ext_tab), "Extrusion Vecteur")
        tabs.addTab(_scrolled(self._prf_tab), "Profil Altimetrique")
        tabs.addTab(_scrolled(self._las_tab), "Nuage de Points")
        tabs.addTab(_scrolled(self._s3d_tab), "Scene 3D QGIS")

        layout.addWidget(tabs)
        self.setLayout(layout)

        self._tab_widgets = [
            self._dem_tab,
            self._ext_tab,
            self._prf_tab,
            self._las_tab,
            self._s3d_tab,
        ]

    def closeEvent(self, event):
        """Cancel active QgsTask before closing to prevent use-after-free."""
        for tab in self._tab_widgets:
            task = getattr(tab, "_active_task", None)
            if task is not None:
                try:
                    task.cancel()
                except Exception as exc:
                    _log(
                        f"closeEvent: annulation tache impossible ({exc})",
                        Qgis.Warning
                    )
        super().closeEvent(event)


# =============================================================================
# Plugin class
# =============================================================================
class GeoRaster3DPlugin:
    """Point d'entree QGIS du plugin GeoRaster3D."""

    def __init__(self, iface):
        self.iface = iface
        self.action = None
        self.dlg = None

    def initGui(self):
        icon_path = os.path.join(os.path.dirname(__file__), "icon.png")
        self.action = QAction(
            QIcon(icon_path),
            "GeoRaster3D",
            self.iface.mainWindow()
        )
        self.action.setStatusTip("Outils 3D pour rasters et vecteurs")
        self.action.triggered.connect(self._open)
        self.iface.addPluginToRasterMenu("&GeoRaster3D", self.action)
        self.iface.addToolBarIcon(self.action)

    def unload(self):
        self.iface.removePluginRasterMenu("&GeoRaster3D", self.action)
        self.iface.removeToolBarIcon(self.action)
        # Thread-safe cleanup of temp files
        with _TMP_LOCK:
            to_delete = list(_TMP_REGISTRY)
            _TMP_REGISTRY.clear()
        for f in to_delete:
            _safe_delete(f)

    def _open(self):
        if self.dlg is None or not self.dlg.isVisible():
            self.dlg = MainDialog3D(
                self.iface, self.iface.mainWindow()
            )
        self.dlg.show()
        self.dlg.raise_()
        self.dlg.activateWindow()
