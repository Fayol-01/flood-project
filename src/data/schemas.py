from pathlib import Path
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field


class BBoxUTM(BaseModel):
    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def bounds_tuple(self) -> Tuple[float, float, float, float]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)


class BBoxWGS84(BaseModel):
    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    @property
    def osmnx_bbox(self) -> Tuple[float, float, float, float]:
        # OSMnx 2.x bbox format: (left, bottom, right, top)
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)


class StudyAreaConfig(BaseModel):
    name: str
    display_name: str
    crs: str = "EPSG:32643"
    bbox_utm: BBoxUTM
    bbox_wgs84: BBoxWGS84
    cell_size: float = 30.0
    nrows: int = 150
    ncols: int = 150
    nodata: float = -9999.0
    description: Optional[str] = None


class ManningClassConfig(BaseModel):
    name: str
    n: float


class ManningConfig(BaseModel):
    default_n: float = 0.030
    classes: Dict[int, ManningClassConfig]


class InfiltrationClassConfig(BaseModel):
    name: str
    rate_mm_hr: float


class InfiltrationConfig(BaseModel):
    default_rate_mm_hr: float = 5.0
    classes: Dict[int, InfiltrationClassConfig]
