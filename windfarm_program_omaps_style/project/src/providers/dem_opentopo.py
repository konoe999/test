import os, tempfile
from urllib.parse import urlencode
from ._http import http_get

def _tiles(minx, miny, maxx, maxy, max_deg):
    x = minx
    while x < maxx:
        xe = min(maxx, x + max_deg)
        y = miny
        while y < maxy:
            ye = min(maxy, y + max_deg)
            yield (x, y, xe, ye)
            y = ye
        x = xe

def fetch_dem_geotiff(bbox, demtype: str, api_key: str, max_deg: float = 1.0, out_path: str = "dem.tif"):
    """
    OpenTopography Global DEM API：按 bbox 拉 DEM（必要时自动分块）并拼接为一个 GeoTIFF。
    - 支持 demtype: COP30 / SRTMGL3 / SRTMGL1 ...
    - api_key 支持“API key: xxxxxxx”格式，会自动清洗。
    """
    if not api_key:
        raise ValueError("OpenTopography API Key 为空。")
    api_key = api_key.split(":")[-1].strip()  # 清洗“API key: xxx”格式

    minx, miny, maxx, maxy = bbox
    tiles = list(_tiles(minx, miny, maxx, maxy, max_deg))

    if len(tiles) == 1:
        west, south, east, north = tiles[0]
        params = {"demtype": demtype, "west": west, "south": south,
                  "east": east, "north": north, "outputFormat": "GTiff", "API_Key": api_key}
        url = "https://portal.opentopography.org/API/globaldem?" + urlencode(params)
        r = http_get(url, timeout=240, max_retries=3)
        with open(out_path, "wb") as f:
            f.write(r.content)
        return out_path

    # 多瓦片 → 拼接
    import rasterio
    from rasterio.merge import merge

    tmp = tempfile.mkdtemp(prefix="dem_tiles_")
    paths = []
    for i, (w, s, e, n) in enumerate(tiles):
        params = {"demtype": demtype, "west": w, "south": s, "east": e, "north": n,
                  "outputFormat": "GTiff", "API_Key": api_key}
        url = "https://portal.opentopography.org/API/globaldem?" + urlencode(params)
        r = http_get(url, timeout=240, max_retries=3)
        p = os.path.join(tmp, f"dem_{i}.tif")
        with open(p, "wb") as f:
            f.write(r.content)
        paths.append(p)

    srcs = [rasterio.open(p) for p in paths]
    mosaic, transform = merge(srcs)
    profile = srcs[0].profile
    profile.update({"height": mosaic.shape[1], "width": mosaic.shape[2], "transform": transform})
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mosaic)
    for s in srcs: s.close()
    return out_path
