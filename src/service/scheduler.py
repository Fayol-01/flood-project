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
    """Fetch upcoming precipitation forecast (mm/hr) from Open-Meteo free API starting at current time."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "precipitation",
        "minutely_15": "precipitation",
        "current": "precipitation",
        "forecast_days": forecast_days,
        "timezone": "Asia/Kolkata",
        "timezone": "auto",
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()

            current_time = data.get("current", {}).get("time", "")
            # Prefer 15-minute resolution starting from current time (convert mm/15min -> mm/hr)
            m15 = data.get("minutely_15", {})
            m15_times = m15.get("time", [])
            m15_precip = m15.get("precipitation", [])
            if m15_times and m15_precip:
                start_idx = 0
                if current_time:
                    for i, t in enumerate(m15_times):
                        if t >= current_time:
                            start_idx = i
                            break
                upcoming_times = m15_times[start_idx:]
                upcoming_rates = [float(p or 0.0) * 4.0 for p in m15_precip[start_idx:]]
                logger.info("Fetched %d 15-min forecast steps from Open-Meteo (from %s).", len(upcoming_rates), current_time or "start")
                return {
                    "times": upcoming_times,
                    "precipitation_mm_hr": upcoming_rates,
                    "resolution_minutes": 15,
                    "live": True,
                }

            # Fallback to hourly precipitation starting at current hour
            hourly = data.get("hourly", {})
            times = hourly.get("time", [])
            precip = hourly.get("precipitation", [])
            logger.info("Fetched %d hours of forecast precipitation from Open-Meteo.", len(precip))
            return {"times": times, "precipitation_mm_hr": [float(p) for p in precip], "live": True}
            start_idx = 0
            if current_time and times:
                cur_hour = current_time[:13]  # YYYY-MM-DDTHH
                for i, t in enumerate(times):
                    if t[:13] >= cur_hour:
                        start_idx = i
                        break
            upcoming_times = times[start_idx:]
            upcoming_rates = [float(p or 0.0) for p in precip[start_idx:]]
            logger.info("Fetched %d hours of forecast precipitation from Open-Meteo (from %s).", len(upcoming_rates), current_time or "start")
            return {
                "times": upcoming_times,
                "precipitation_mm_hr": upcoming_rates,
                "resolution_minutes": 60,
                "live": True,
            }
    except Exception as e:
        logger.warning("Failed to reach Open-Meteo API: %s.", e)
        synth_precip = [0.0] * 6
        synth_times = [f"T+{i}h" for i in range(len(synth_precip))]
        return {"times": synth_times, "precipitation_mm_hr": synth_precip, "live": False}
        synth_precip = [0.0] * 12
        synth_times = [f"T+{i * 5}m" for i in range(len(synth_precip))]
        return {"times": synth_times, "precipitation_mm_hr": synth_precip, "resolution_minutes": 5, "live": False}
