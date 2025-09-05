
from __future__ import annotations
import os, zipfile, xml.etree.ElementTree as ET
import numpy as np

def _read_kml_from_kmz(path: str) -> str:
    with zipfile.ZipFile(path, 'r') as z:
        kml_name = None
        for name in z.namelist():
            if name.lower().endswith(".kml"):
                if os.path.basename(name).lower()=="doc.kml":
                    kml_name = name; break
                if kml_name is None: kml_name = name
        if kml_name is None: raise ValueError("KMZ 中未找到 .kml")
        return z.read(kml_name).decode("utf-8", errors="ignore")

def load_polygon(path: str) -> np.ndarray:
    if path.lower().endswith(".kmz"): txt = _read_kml_from_kmz(path)
    else: txt = open(path,"r",encoding="utf-8",errors="ignore").read()
    root = ET.fromstring(txt); ns={"kml":"http://www.opengis.net/kml/2.2"}
    coords_nodes = root.findall(".//kml:Polygon//kml:coordinates", ns) or \
                   root.findall(".//kml:LinearRing//kml:coordinates", ns) or \
                   root.findall(".//kml:coordinates", ns)
    if not coords_nodes: raise ValueError("KML 中未找到 <coordinates>")
    pts=[]
    for token in (coords_nodes[0].text or "").replace("\n"," ").split():
        parts=token.split(",")
        if len(parts)>=2:
            try: pts.append((float(parts[0]), float(parts[1])))
            except: pass
    if len(pts)<3: raise ValueError("坐标点不足")
    return np.asarray(pts, dtype=float)

def polygon_to_bbox(poly: np.ndarray):
    poly = np.asarray(poly, float)
    return (float(poly[:,0].min()), float(poly[:,1].min()),
            float(poly[:,0].max()), float(poly[:,1].max()))
