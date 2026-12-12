"""Fit and plot power-law spectra from region_flux_table CSV files."""

import argparse

import numpy as np
from astropy.table import Table


def fit_flux_spectrum(csv_file, *, region=None, flux_column='net_flux_jy', error_column=None, output_plot=None):
    """Fit S = S0 (frequency/reference_frequency)**alpha for one region.

    Frequencies are in Hz and fluxes in Jy. flux_column selects the flux
    density column (default: net_flux_jy; use raw_flux_jy before background
    subtraction). Invalid or nonpositive values are
    excluded. With error_column, uncertainties in log(S) are approximated by
    sigma_S/S and treated as independent known errors. Without it, ordinary
    least squares is used and the slope error comes from residual scatter;
    two-point unweighted fits cannot estimate this error and return NaN.
    Returns a dictionary and optionally saves a log-log plot.
    """
    table = Table.read(csv_file, format='ascii.csv')
    required = {'region', 'frequency_hz', flux_column}
    if not required.issubset(table.colnames):
        raise ValueError(f'Missing CSV columns: {sorted(required - set(table.colnames))}')
    regions = np.unique(table['region'])
    if region is None:
        if len(regions) != 1:
            raise ValueError('Select a region when the table contains multiple regions.')
        region = regions[0]
    selected = table[np.asarray(table['region']).astype(str) == str(region)]
    if not len(selected):
        raise ValueError(f'Region {region} not found.')
    freq = np.asarray(selected['frequency_hz'], dtype=float)
    flux = np.asarray(selected[flux_column], dtype=float)
    valid = np.isfinite(freq) & np.isfinite(flux) & (freq > 0) & (flux > 0)
    errors = None
    if error_column is not None:
        if error_column not in selected.colnames:
            raise ValueError(f'Missing error column: {error_column}')
        errors = np.asarray(selected[error_column], dtype=float)
        valid &= np.isfinite(errors) & (errors > 0)
        errors = errors[valid]
    freq, flux = freq[valid], flux[valid]
    if len(freq) < 2 or len(np.unique(freq)) < 2:
        raise ValueError('At least two valid, distinct frequencies are required.')
    reference = float(np.exp(np.mean(np.log(freq))))
    x, y = np.log(freq / reference), np.log(flux)
    design = np.column_stack((np.ones(len(x)), x))
    weights = np.ones(len(x)) if errors is None else (flux / errors)**2
    matrix = design.T @ (weights[:, None] * design)
    covariance = np.linalg.inv(matrix)
    intercept, alpha = covariance @ (design.T @ (weights * y))
    if errors is None:
        covariance *= np.sum((y - design @ [intercept, alpha])**2) / (len(x) - 2) if len(x) > 2 else np.nan
    result = {'region': str(region), 'alpha': float(alpha), 'alpha_error': float(np.sqrt(covariance[1, 1])),
              'reference_frequency_hz': reference, 'reference_flux_jy': float(np.exp(intercept)),
              'n_points': len(freq), 'weighted': errors is not None, 'flux_column': flux_column}
    if output_plot is not None:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.errorbar(freq / 1e9, flux, yerr=errors, fmt='o', label=flux_column)
        grid = np.geomspace(freq.min(), freq.max(), 200)
        ax.plot(grid / 1e9, np.exp(intercept) * (grid / reference)**alpha,
                label=f'α = {alpha:.3f} ± {result["alpha_error"]:.3f}')
        ax.set(xscale='log', yscale='log', xlabel='Frequency (GHz)', ylabel='Flux density (Jy)', title=f'Region {region}')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_plot)
        plt.close(fig)
    return result


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_file')
    parser.add_argument('--region')
    parser.add_argument('--flux-column', default='net_flux_jy',
                        help='Flux column in Jy (default: net_flux_jy; use raw_flux_jy for unsubtracted flux)')
    parser.add_argument('--error-column', help='Uncertainty column in Jy for the selected flux column')
    parser.add_argument('--plot', help='Output plot filename, e.g. spectrum.png')
    args = parser.parse_args()
    result = fit_flux_spectrum(args.csv_file, region=args.region, flux_column=args.flux_column,
                               error_column=args.error_column, output_plot=args.plot)
    for key, value in result.items():
        print(f'{key}: {value}')


if __name__ == '__main__':
    cli()
