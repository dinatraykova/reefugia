import xarray as xr
import copernicusmarine

from reefugia import constants

# Copernicus Marine dataset IDs for each SST product (variable analysed_sst, in K)
SST_DATASETS = {
    "ostia": "METOFFICE-GLO-SST-L4-REP-OBS-SST",
    "c3s": "C3S-GLO-SST-L4-REP-OBS-SST",
}

# Bounding boxes for key coral reef regions
# TODO: replace with proper polygon boundaries from regionmask for finer analysis
REGIONS = {
    "coral_triangle": {
        # Philippines to the Solomon Islands (Veron et al. 2009)
        "min_lon": 110.0,
        "max_lon": 163.0,
        "min_lat": -15.0,
        "max_lat": 20.0,
    },
    "andaman_sea": {
        # Extends 92°E to 100°E, 4°N to 20°N
        "min_lon": 92.0,
        "max_lon": 100.0,
        "min_lat": 5.0,
        "max_lat": 16.0,
    },
        "great_barrier_reef": {
        # Torres Strait (9°S) to Lady Elliot Island (24°S), along Queensland coast
        "min_lon": 142.0,
        "max_lon": 154.0,
        "min_lat": -24.5,
        "max_lat":  -9.0,
    },
    "red_sea": {
        # Bab-el-Mandeb strait (12°N) to Gulf of Suez/Aqaba (30°N)
        "min_lon":  32.0,
        "max_lon":  43.5,
        "min_lat":  12.0,
        "max_lat":  30.0,
    },
}

def get_region(region_name: str) -> dict:
    """Bounding box for a named region."""
    if region_name not in REGIONS:
        raise ValueError(f"Unknown region '{region_name}'. Available regions: {list(REGIONS.keys())}")
    return REGIONS[region_name]

def dataset_id(product: str = None) -> str:
    """Copernicus dataset ID for an SST product (default constants.SST_PRODUCT)."""
    product = product or constants.SST_PRODUCT
    if product not in SST_DATASETS:
        raise ValueError(f"Unknown SST product '{product}'. Options: {list(SST_DATASETS)}")
    return SST_DATASETS[product]

def fetch_data(region_name: str, start: str, end: str, product: str = None):
    """Copernicus SST for a region and date range (in Kelvin), from
    constants.SST_PRODUCT unless another product is given."""

    region = get_region(region_name)

    dataset = copernicusmarine.open_dataset(
        dataset_id=dataset_id(product),
        minimum_longitude=region["min_lon"],
        maximum_longitude=region["max_lon"],
        minimum_latitude=region["min_lat"],
        maximum_latitude=region["max_lat"],
        start_datetime=start,
        end_datetime=end,
        variables=["analysed_sst"],
    )
    return dataset