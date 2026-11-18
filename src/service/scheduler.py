"""Open-Meteo automated forecast fetching scheduler."""

import logging
from typing import Dict, List, Optional
import httpx
import numpy as np

logger = logging.getLogger(__name__)

# Thiruvananthapuram Central Catchment Centroid
DEFAULT_LAT = 8.505
DEFAULT_LON = 76.950


async def fetch_openmeteo_forecast(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    forecast_days: int = 1,
) -> Dict[str, List[float]]:
    """Fetch hourly precipitation forecast (mm/hr) from Open-Meteo free API."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "precipitation",
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            hourly = data.get("hourly", {})
            times = hourly.get("time", [])
            precip = hourly.get("precipitation", [])
            logger.info("Fetched %d hours of forecast precipitation from Open-Meteo.", len(precip))
            return {"times": times, "precipitation_mm_hr": [float(p) for p in precip]}
    except Exception as e:
        logger.warning("Failed to reach Open-Meteo API: %s. Falling back to synthetic design storm.", e)
        # Fallback to 6-hour convective storm
        synth_precip = [0.0, 5.0, 35.0, 85.0, 45.0, 10.0]
        synth_times = [f"T+{i}h" for i in range(len(synth_precip))]
        return {"times": synth_times, "precipitation_mm_hr": synth_precip}
