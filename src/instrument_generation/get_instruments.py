"""This script will generate all instrument cache files.

This script holds the definitions for all cached instrument files available
through the synthesizer-download tool and importable from the
synthesizer.instruments module.

Note that this script requires extra dependencies not installed by default
in Synthesizer (nor listed as optional dependencies since they are
telescope specific). These include:

    - stpsf (For JWST and Roman PSFs)

The Spitzer and WISE PSFs are downloaded from IRSA.

Example usage:
    python get_instruments.py
"""

import io
import tarfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import stpsf
from astropy.io import fits

from synthesizer.instruments import (
    HSTACSWFC,
    HSTWFC3IR,
    HSTWFC3UVIS,
    JWSTMIRI,
    WISE,
    EuclidNISP,
    EuclidVIS,
    HSTACSWFCMedium,
    HSTACSWFCNarrow,
    HSTACSWFCWide,
    HSTWFC3IRMedium,
    HSTWFC3IRNarrow,
    HSTWFC3IRWide,
    HSTWFC3UVISMedium,
    HSTWFC3UVISNarrow,
    HSTWFC3UVISWide,
    JWSTNIRCam,
    JWSTNIRCamMedium,
    JWSTNIRCamNarrow,
    JWSTNIRCamWide,
    JWSTNIRISSImager,
    RomanWFIImager,
    SpitzerIRAC,
)

# Define where IRSA serves the Spitzer IRAC PRFs and WISE Atlas image PSFs
IRAC_PRF_URL = (
    "https://irsa.ipac.caltech.edu/data/SPITZER/docs/irac/calibrationfiles/"
    "psfprf/070131_prfs.tar"
)
WISE_PSF_URL = (
    "https://irsa.ipac.caltech.edu/data/WISE/docs/release/All-Sky/expsup/"
    "figures/PSF_{band}.V4.fits"
)

# Get the cache file location
THIS_DIR = Path(__file__).resolve().parent
INSTRUMENT_CACHE_DIR = (
    THIS_DIR / ".." / "synthesizer" / "instruments" / "instrument_cache"
).resolve()


def _write_cached_instrument(inst, inst_cls):
    """Write a premade specialised instrument to its cache filepath.

    Args:
        inst: The instrument instance to serialise.
        inst_cls: The premade instrument class defining the cache filepath.
    """
    # Resolve the output path from the specialised premade class itself so the
    # generator cannot drift out of sync with the loader expectations.
    cache_path = Path(inst_cls._instrument_cache_file)

    # Ensure the parent cache directory exists before writing the file.
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialise the cached instrument into its canonical HDF5 location.
    with h5py.File(cache_path, "w") as hdf:
        inst.to_hdf5(hdf)


def _cut_psf_around_peak(psf, half_width):
    """Cut a square out of a PSF with the peak in the central pixel.

    Args:
        psf (np.ndarray): The PSF image.
        half_width (int): The number of pixels to keep either side of the
            peak.

    Returns:
        np.ndarray: The cut out PSF with a width of 2 * half_width + 1.
    """
    # Find the peak of the PSF
    row, col = np.unravel_index(np.argmax(psf), psf.shape)

    return psf[
        row - half_width : row + half_width + 1,
        col - half_width : col + half_width + 1,
    ]


def make_and_write_jwst_nircam():
    """Generate the JWST NIRCam instrument cache file.

    This will generate the NIRCam instrument cache file with all filters and
    PSFs.

    Note that we oversample the PSFs by a factor of 2 and normalise them.
    """
    # First create the PSFs for all the NIRCam filters
    psfs = {}
    nc = stpsf.NIRCam()
    for nc_filt in JWSTNIRCam.available_filters:
        print(f"Generating PSF for {nc_filt}")
        nc.filter = nc_filt.split(".")[-1]

        # Every filter shares the short wavelength pixel scale in the
        # premade instrument, so the long wavelength PSFs must too
        nc.pixelscale = 0.031
        psf = nc.calc_psf(oversample=2)

        # Normalise the PSF so it conserves flux, any throughput lost in
        # the optics is already in the filter transmission curve
        psfs[nc_filt] = psf[0].data / psf[0].data.sum()

    # Now create the NIRCam instrument with the PSFs
    nircam = JWSTNIRCam(psfs=psfs, psf_resample_factor=2)

    # Now we can extract the psfs we need for each of the subset instruments
    # (there's no point paying the cost of generating them again)
    psfs_wide = {filt: psfs[filt] for filt in JWSTNIRCamWide.available_filters}
    psfs_medium = {
        filt: psfs[filt] for filt in JWSTNIRCamMedium.available_filters
    }
    psfs_narrow = {
        filt: psfs[filt] for filt in JWSTNIRCamNarrow.available_filters
    }

    # Now we can create the NIRCamWide, NIRCamMedium and
    # NIRCamNarrow instruments
    nircam_wide = JWSTNIRCamWide(psfs=psfs_wide, psf_resample_factor=2)
    nircam_medium = JWSTNIRCamMedium(psfs=psfs_medium, psf_resample_factor=2)
    nircam_narrow = JWSTNIRCamNarrow(psfs=psfs_narrow, psf_resample_factor=2)

    # Finally we can write each instrument to disk.
    _write_cached_instrument(nircam, JWSTNIRCam)
    _write_cached_instrument(nircam_wide, JWSTNIRCamWide)
    _write_cached_instrument(nircam_medium, JWSTNIRCamMedium)
    _write_cached_instrument(nircam_narrow, JWSTNIRCamNarrow)


def make_and_write_jwst_miri():
    """Generate the JWST MIRI instrument cache file.

    This will generate the MIRI instrument cache file with all filters and
    PSFs.

    Note that we oversample the PSFs by a factor of 2 and normalise them.
    """
    # First create the PSFs for all the MIRI filters
    psfs = {}
    miri = stpsf.MIRI()
    for miri_filt in JWSTMIRI.available_filters:
        print(f"Generating PSF for {miri_filt}")
        miri.filter = miri_filt.split(".")[-1]
        psf = miri.calc_psf(oversample=2)

        # Normalise the PSF so it conserves flux, any throughput lost in
        # the optics is already in the filter transmission curve
        psfs[miri_filt] = psf[0].data / psf[0].data.sum()

    # Now create the MIRI instrument with the PSFs
    miri_inst = JWSTMIRI(psfs=psfs, psf_resample_factor=2)

    # Finally we can write the instrument to disk.
    _write_cached_instrument(miri_inst, JWSTMIRI)


def make_and_write_jwst_niriss():
    """Generate the JWST NIRISS instrument cache file.

    This will generate the NIRISS instrument cache file with all filters and
    PSFs.

    Note that we oversample the PSFs by a factor of 2 and normalise them.
    """
    # First create the PSFs for all the NIRISS filters
    psfs = {}
    niriss = stpsf.NIRISS()
    for niriss_filt in JWSTNIRISSImager.available_filters:
        print(f"Generating PSF for {niriss_filt}")
        niriss.filter = niriss_filt.split(".")[-1]

        # Sample the PSF on the pixel scale of the premade instrument
        niriss.pixelscale = 0.066
        psf = niriss.calc_psf(oversample=2)

        # Normalise the PSF so it conserves flux, any throughput lost in
        # the optics is already in the filter transmission curve
        psfs[niriss_filt] = psf[0].data / psf[0].data.sum()

    # Now create the NIRISS instrument with the PSFs
    niriss_inst = JWSTNIRISSImager(psfs=psfs, psf_resample_factor=2)

    # Finally we can write the instrument to disk.
    _write_cached_instrument(niriss_inst, JWSTNIRISSImager)


def make_and_write_roman_wfi():
    """Generate the Roman WFI instrument cache file.

    This will generate the WFI instrument cache file with all filters and
    PSFs.

    Note that we oversample the PSFs by a factor of 2, normalise them, and
    use the PSF at the centre of the default detector (WFI01).
    """
    # First create the PSFs for all the WFI filters
    psfs = {}
    wfi = stpsf.WFI()
    for wfi_filt in RomanWFIImager.available_filters:
        print(f"Generating PSF for {wfi_filt}")
        wfi.filter = wfi_filt.split(".")[-1]

        # Sample the PSF on the pixel scale of the premade instrument
        wfi.pixelscale = 0.11
        psf = wfi.calc_psf(oversample=2)

        # Normalise the PSF so it conserves flux, any throughput lost in
        # the optics is already in the filter transmission curve
        psfs[wfi_filt] = psf[0].data / psf[0].data.sum()

    # Now create the WFI instrument with the PSFs
    wfi_inst = RomanWFIImager(psfs=psfs, psf_resample_factor=2)

    # Finally we can write the instrument to disk.
    _write_cached_instrument(wfi_inst, RomanWFIImager)


def make_and_write_spitzer_irac():
    """Generate the Spitzer IRAC instrument cache file.

    This will generate the IRAC instrument cache file with all filters and
    PRFs.

    The PRFs are the cryogenic array centre PRFs provided by IRSA, which are
    sampled at 1/5 of a native pixel.
    """
    # Download the archive of PRFs
    print(f"Downloading {IRAC_PRF_URL}")
    with urllib.request.urlopen(IRAC_PRF_URL) as response:
        archive = tarfile.open(fileobj=io.BytesIO(response.read()))

    # Extract the array centre PRF for each channel
    psfs = {}
    for irac_filt in SpitzerIRAC.available_filters:
        channel = irac_filt[-1]
        prf_file = archive.extractfile(f"./IRAC{channel}_col129_row129.fits")
        prf = fits.getdata(io.BytesIO(prf_file.read())).astype(np.float64)

        # The peaks are not at the centre of the arrays, so cut out the
        # largest square we can centre on the peak in every channel
        prf = _cut_psf_around_peak(prf, 61)

        # The PRFs are not normalised
        psfs[irac_filt] = prf / prf.sum()

    # Now create the IRAC instrument with the PRFs
    irac_inst = SpitzerIRAC(psfs=psfs, psf_resample_factor=5)

    # Finally we can write the instrument to disk.
    _write_cached_instrument(irac_inst, SpitzerIRAC)


def make_and_write_wise():
    """Generate the WISE instrument cache file.

    This will generate the WISE instrument cache file with all filters and
    PSFs.

    The PSFs are the Atlas image PSFs provided by IRSA, which are sampled at
    1/5 of an Atlas image pixel. These are well sampled by the Atlas image
    pixels so we bin them onto those pixels.
    """
    psfs = {}
    for wise_filt in WISE.available_filters:
        # Download the PSF for this band
        url = WISE_PSF_URL.format(band=wise_filt.split(".")[-1])
        print(f"Downloading {url}")
        with urllib.request.urlopen(url) as response:
            psf = fits.getdata(io.BytesIO(response.read())).astype(np.float64)

        # Find how many whole Atlas image pixels fit either side of the one
        # centred on the peak
        peak = np.unravel_index(np.argmax(psf), psf.shape)
        npix = min(
            (edge - 2) // 5
            for p, n in zip(peak, psf.shape)
            for edge in (p, n - 1 - p)
        )

        # Cut out those pixels and sum each block of 5x5 samples
        psf = _cut_psf_around_peak(psf, 5 * npix + 2)
        width = 2 * npix + 1
        psf = psf.reshape(width, 5, width, 5).sum(axis=(1, 3))

        # The PSFs are not normalised
        psfs[wise_filt] = psf / psf.sum()

    # Now create the WISE instrument with the PSFs
    wise_inst = WISE(psfs=psfs)

    # Finally we can write the instrument to disk.
    _write_cached_instrument(wise_inst, WISE)


def make_and_write_hst_wfc3_uv():
    """Generate the HST WFC3 UVIS instrument cache file.

    This will generate the WFC3 UVIS instrument cache files.
    """
    # Now create the WFC3 UVIS instrument with the PSFs
    wfc3uv_inst = HSTWFC3UVIS()

    # Finally we can write the parent instrument to disk.
    _write_cached_instrument(wfc3uv_inst, HSTWFC3UVIS)

    # Now generate the HST WFC3 UVIS wide, medium and narrow filters
    wfc3uv_wide = HSTWFC3UVISWide()
    wfc3uv_medium = HSTWFC3UVISMedium()
    wfc3uv_narrow = HSTWFC3UVISNarrow()

    # Finally we can write each subset instrument to disk.
    _write_cached_instrument(wfc3uv_wide, HSTWFC3UVISWide)
    _write_cached_instrument(wfc3uv_medium, HSTWFC3UVISMedium)
    _write_cached_instrument(wfc3uv_narrow, HSTWFC3UVISNarrow)


def make_and_write_hst_wfc3_ir():
    """Generate the HST WFC3 IR instrument cache file.

    This will generate the WFC3 IR instrument cache files.
    """
    # Now create the WFC3 IR instrument with the PSFs
    wfc3ir_inst = HSTWFC3IR()

    # Finally we can write the parent instrument to disk.
    _write_cached_instrument(wfc3ir_inst, HSTWFC3IR)

    # Now generate the HST WFC3 IR wide, medium and narrow filters
    wfc3ir_wide = HSTWFC3IRWide()
    wfc3ir_medium = HSTWFC3IRMedium()
    wfc3ir_narrow = HSTWFC3IRNarrow()

    # Finally we can write each subset instrument to disk.
    _write_cached_instrument(wfc3ir_wide, HSTWFC3IRWide)
    _write_cached_instrument(wfc3ir_medium, HSTWFC3IRMedium)
    _write_cached_instrument(wfc3ir_narrow, HSTWFC3IRNarrow)


def make_and_write_hst_acswfc():
    """Generate the HST ACS WFC instrument cache file.

    This will generate the ACS WFC instrument cache files.
    """
    # Now create the ACS WFC instrument with the PSFs
    acswfc_inst = HSTACSWFC()

    # Finally we can write the parent instrument to disk.
    _write_cached_instrument(acswfc_inst, HSTACSWFC)

    # Now generate the HST ACS WFC wide, medium and narrow filters
    acswfc_wide = HSTACSWFCWide()
    acswfc_medium = HSTACSWFCMedium()
    acswfc_narrow = HSTACSWFCNarrow()

    # Finally we can write each subset instrument to disk.
    _write_cached_instrument(acswfc_wide, HSTACSWFCWide)
    _write_cached_instrument(acswfc_medium, HSTACSWFCMedium)
    _write_cached_instrument(acswfc_narrow, HSTACSWFCNarrow)


def make_and_write_euclid():
    """Generate the Euclid instrument cache file.

    This will generate the Euclid instrument cache files.
    """
    # Now create the Euclid instrument with the PSFs
    euclid_inst = EuclidNISP()

    # Finally we can write the NISP instrument to disk.
    _write_cached_instrument(euclid_inst, EuclidNISP)

    # Now generate the Euclid VIS instrument
    euclid_vis = EuclidVIS()

    # Finally we can write the VIS instrument to disk.
    _write_cached_instrument(euclid_vis, EuclidVIS)


if __name__ == "__main__":
    # Create the cache directory tree if it does not already exist.
    INSTRUMENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Generate the instruments.
    make_and_write_jwst_nircam()
    make_and_write_jwst_miri()
    make_and_write_jwst_niriss()
    make_and_write_roman_wfi()
    make_and_write_spitzer_irac()
    make_and_write_wise()
    make_and_write_hst_wfc3_uv()
    make_and_write_hst_wfc3_ir()
    make_and_write_hst_acswfc()
    make_and_write_euclid()
