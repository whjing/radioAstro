from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS
from radioastro.cube_pipeline import build_cubes
from radioastro.rm_synthesis import rmsynthesis


class CubeFlowTests(unittest.TestCase):
    def test_faraday_moments_nonunit_spacing(self):
        from radioastro.polarimetry import make_faraday_moment
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, [1e9])
            header = fits.getheader(next(root.glob('*.q.image.fits')))
            header.update(CTYPE3="FDEP", CRVAL3=12., CDELT3=-2., CRPIX3=1.)
            data = np.broadcast_to(np.array([4., 4., 0.])[:, None, None], (3, 4, 4))
            fits.writeto(root/'faraday.fits', data, header)
            make_faraday_moment(root/'faraday.fits', root/'result', sigma=1.)
            for index, value in enumerate([16., 11., 1.]):
                np.testing.assert_allclose(fits.getdata(root/f'result_M{index}.fits'), value)

    def test_polarization_fits_and_units(self):
        from astropy import units as u
        from radioastro import get_pi_pa, read_frequencies
        from radioastro.polarimetry import get_rm
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frequencies = [1e9, 1.5e9, 2.5e9]
            q, stokes_u = build_cubes(self.fixture(root, frequencies), root/'cubes', 20., 5.)
            pi, pa = get_pi_pa(q, stokes_u, root/'pi.fits', root/'pa.fits')
            np.testing.assert_allclose(pi, np.sqrt(2))
            np.testing.assert_allclose(pa, 22.5)
            for name, unit in [('pi', 'Jy/beam'), ('pa', 'deg')]:
                with fits.open(root/f'{name}.fits') as hdul:
                    self.assertEqual(hdul[0].header['BUNIT'], unit)
                    np.testing.assert_allclose(read_frequencies(hdul), frequencies)
            hi, lo = 2*u.GHz, 1*u.GHz
            for name, freq in [('hi', hi), ('lo', lo)]:
                angle = np.rad2deg(10 * freq.to_value(u.m, equivalencies=u.spectral())**2)
                fits.writeto(root/f'{name}.fits', np.full((3, 3), angle))
            rm, hdr = get_rm(root/'hi.fits', root/'lo.fits', hi, lo, root/'rm.fits')
            np.testing.assert_allclose(rm, 10)
            self.assertEqual(hdr['BUNIT'], 'rad/m^2')

    def test_tt_preparation_and_smoothing(self):
        from radioastro.specAnalysis import format_data
        from radioastro.image import smooth_to_beam
        from astropy import units as u
        from radio_beam import Beam
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, [1e9, 2e9])
            first, second = sorted(root.glob('*.q.image.fits'))
            a, b, _, shape = format_data(first, second, None, 20, 40)
            self.assertEqual(shape, (32, 32))
            self.assertAlmostEqual(a[16, 16], 4., places=3)
            self.assertAlmostEqual(b[16, 16], 1.)
            with fits.open(first) as hdul:
                smoothed = smooth_to_beam(hdul[0], Beam(40*u.arcsec))
                self.assertAlmostEqual(smoothed.data[16, 16], 4., places=3)

    def test_irregular_cube_analysis(self):
        from radioastro.region_flux import region_flux_table
        from radioastro.spectral_index import spectral_index_maps, subtract_region_background
        from radioastro.flux_spectrum import fit_flux_spectrum
        from radioastro.fluxdensity import compute_flux_density
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frequencies = np.array([1e9, 1.5e9, 2.5e9])
            manifest = self.fixture(root, frequencies)
            q, _ = build_cubes(manifest, root/'cubes', 20., 5.)
            with fits.open(q, mode='update') as hdul:
                data = hdul[0].data
                data[:] = np.arange(1, 4)[:, None, None]
                data[:, 12:20, 12:20] += (1e9 / frequencies)[:, None, None]
            src, bg = root/'src.reg', root/'bg.reg'
            src.write_text('image\ncircle(16,16,3) # text={target}\n')
            bg.write_text('image\ncircle(6,6,3)\n')
            csv = root/'flux.csv'
            table = region_flux_table(q, src, bg, output_file=csv)
            np.testing.assert_allclose(table['background_mean_jy_beam'], [1, 2, 3])
            self.assertAlmostEqual(fit_flux_spectrum(csv)['alpha'], -1.)
            old = compute_flux_density(str(q), str(src), str(bg))
            # pyregion includes pixel centres on the circle edge, regions excludes them.
            for row, new in zip(old, table):
                expected = new['net_flux_jy'] * row['Npix'] / new['source_pixels']
                self.assertAlmostEqual(row['IntFlux_bgsub'], expected, delta=.0051)
            raw = compute_flux_density(str(q), str(src))
            self.assertEqual(raw[0]['IntFlux_raw'], raw[0]['IntFlux_bgsub'])
            clean = subtract_region_background(q, root/'clean.fits', bg)
            alpha, error = spectral_index_maps(clean, .01)
            self.assertAlmostEqual(alpha.data[16, 16], -1.)
            self.assertTrue(np.isfinite(error.data[16, 16]))
            self.assertTrue(np.isnan(alpha.data[5, 5]))

    def test_cli_exit_codes(self):
        from radioastro.cli import main
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root, [1e9, 2e9])
            config = root/'config.yaml'
            config.write_text('log_dir: logs\ncube: {manifest: bands.yaml, output: cubes, beam_arcsec: 20, grid_arcsec: 5}\n')
            self.assertEqual(main(['rm3d-pipeline', '--config', str(config), '--action', 'cube']), 0)
            with patch('radioastro.image.beam_report', return_value=[(1000, 20, 20)]):
                self.assertEqual(main(['beam-report', '--pattern', '*.fits', '--output', 'beam.png']), 0)

    def fixture(self, root, frequencies):
        grid = WCS(naxis=2)
        grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        grid.wcs.crval = [250., -50.]
        grid.wcs.crpix = [16.5, 16.5]
        grid.wcs.cdelt = [-5/3600, 5/3600]
        header = grid.to_header()
        header['BUNIT'] = 'Jy/beam'
        header['BMAJ'] = header['BMIN'] = 20/3600
        header['BPA'] = 0.
        rows = []
        for i, frequency in enumerate(frequencies, 1):
            stem = f'source.band{i:02d}.{frequency/1e6:.0f}'
            rows.append(dict(stem=stem, frequency_hz=float(frequency), status='ok'))
            for component in 'qu':
                fits.writeto(root/f'{stem}.{component}.image.fits', np.ones((32,32)), header)
        rows.append(dict(stem='empty', frequency_hz=3e9, status='empty'))
        manifest = root/'bands.yaml'
        manifest.write_text(yaml.safe_dump(rows))
        return manifest

    def test_irregular_manifest_frequencies_are_readable_through_fits_wcs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frequencies = [1.1e9, 1.4e9, 2.2e9]
            manifest = self.fixture(root, frequencies)
            q, u = build_cubes(manifest, root/'cubes', 40., 10.)
            with fits.open(q) as hdul:
                self.assertEqual(hdul[0].shape, (3,16,16))
                np.testing.assert_array_equal(hdul['FREQUENCY'].data['FREQUENCY'].ravel(), frequencies)
                wcs = WCS(hdul[0].header, hdul)
                sky = wcs.all_pix2world([[0,0,k] for k in range(3)], 0)
                np.testing.assert_allclose(sky[:,2], frequencies)
                self.assertEqual(hdul[0].header['CTYPE3'], 'FREQ-TAB')
                # Jy/beam must scale with the enlarged beam's solid angle.
                self.assertAlmostEqual(hdul[0].data[0,8,8], 4., places=2)
            with patch('radioastro.rm_synthesis.require_commands'), patch('radioastro.rm_synthesis.run') as run:
                rmsynthesis(q, u, root/'frequency.txt', None, None)
            np.testing.assert_allclose(np.loadtxt(root/'frequency.txt'), frequencies)
            run.assert_called_once()

    def test_missing_paired_band_stops_before_writing_cubes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self.fixture(root, [1.1e9, 1.4e9])
            (root/'source.band02.1400.u.image.fits').unlink()
            with self.assertRaises(FileNotFoundError):
                build_cubes(manifest, root/'cubes', 40., 10.)
            self.assertFalse((root/'cubes/q.fits').exists())

    def test_too_small_common_beam_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self.fixture(root, [1.1e9, 1.4e9])
            with self.assertRaises(ValueError):
                build_cubes(manifest, root/'cubes', 10., 10.)


    def test_equal_beam_preserves_flux_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=self.fixture(root,[1.1e9,1.4e9])
            q,_=build_cubes(manifest,root/'cubes',20.,5.)
            np.testing.assert_allclose(fits.getdata(q),1.,rtol=1e-6)

    def test_legacy_single_stokes_uses_shared_builder(self):
        from radioastro.legacy_cube import make_cube
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.fixture(root,[1.1e9,1.4e9])
            for band,freq in ((1,1100),(2,1400)):
                shutil.copyfile(root/f'source.band{band:02d}.{freq}.q.image.fits',root/f'source.{freq}.q.image.fits')
            output=root/'legacy.fits'
            make_cube(root/'source','q',output,40.,10.,1100,1400,300)
            with fits.open(output) as hdul:
                self.assertEqual(hdul[0].shape,(2,16,16))
                np.testing.assert_allclose(hdul['FREQUENCY'].data['FREQUENCY'].ravel(),[1.1e9,1.4e9])
