# -*- coding: utf-8 -*-


def classFactory(iface):
    from .georaster3d import GeoRaster3DPlugin
    return GeoRaster3DPlugin(iface)
