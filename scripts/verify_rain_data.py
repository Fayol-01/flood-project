import glob
import h5py
import xarray as xr
import numpy as np

def verify_imerg():
    files = sorted(glob.glob('data/raw/imerg/*.HDF5'))
    print('=== GPM IMERG Verification ===')
    print(f'Total HDF5 files found: {len(files)}')
    if len(files) == 0:
        print('No IMERG files found!')
        return False
    
    first_file = files[0]
    last_file = files[-1]
    print(f'First file: {first_file}')
    print(f'Last file:  {last_file}')
    
    with h5py.File(first_file, 'r') as f:
        grid = f['Grid']
        precip = grid['precipitation'][:]
        lat = grid['lat'][:]
        lon = grid['lon'][:]
        print(f'Precipitation dataset shape: {precip.shape}')
        print(f'Lat range: [{lat.min():.2f}, {lat.max():.2f}], count: {len(lat)}')
        print(f'Lon range: [{lon.min():.2f}, {lon.max():.2f}], count: {len(lon)}')
        valid_vals = precip[precip >= 0]
        print(f'Global precipitation range (file 0): {valid_vals.min():.2f} to {valid_vals.max():.2f} mm/hr')
    
    print('Checking file integrity across all 192 granules...')
    corrupt = []
    for fp in files:
        try:
            with h5py.File(fp, 'r') as f:
                _ = f['Grid/precipitation'].shape
        except Exception as e:
            corrupt.append((fp, str(e)))
    
    if corrupt:
        print(f'WARNING: {len(corrupt)} files appear corrupted:')
        for c in corrupt[:5]:
            print('  ', c)
        return False
    else:
        print(f'All {len(files)} IMERG files verified intact and valid HDF5!')
        return True

def verify_era5():
    print('\n=== ERA5 Verification ===')
    ds = xr.open_dataset('data/raw/era5/era5_kerala_aug2018.nc')
    print(f'ERA5 variables: {list(ds.data_vars)}')
    print(f'ERA5 dimensions: {dict(ds.dims)}')
    var = 'tp' if 'tp' in ds else list(ds.data_vars)[0]
    tp = ds[var].values
    print(f'Rainfall variable: {var}, min: {np.nanmin(tp):.5f}, max: {np.nanmax(tp):.5f} m')
    print(f'Max hourly rainfall: {np.nanmax(tp) * 1000:.2f} mm/hr')
    print('ERA5 file verified intact!')

if __name__ == '__main__':
    v1 = verify_imerg()
    verify_era5()
