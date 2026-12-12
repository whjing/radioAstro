"""Radioastro cube and RM synthesis configuration pipeline."""
from pathlib import Path
import yaml
from .cube_pipeline import build_cubes


def run_pipeline(config_path, stage="all"):
    if stage not in ("cube", "rmsynth", "all"):
        raise ValueError("stage must be cube, rmsynth or all")
    path = Path(config_path).expanduser().resolve()
    with path.open() as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a YAML mapping")
    resolve = lambda value: (path.parent/value).resolve()
    settings = cfg['cube']
    output = resolve(settings['output'])
    import fcntl
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.cube.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if stage in ('cube', 'all'):
            result = build_cubes(resolve(settings['manifest']), output, settings['beam_arcsec'], settings['grid_arcsec'])
            if stage == 'cube':
                return result
        from .rm_synthesis import rmsynthesis
        rm = cfg.get('rm', {})
        frequency_file = resolve(rm.get('frequency_file', str(output/'frequency.txt')))
        return rmsynthesis(output/'q.fits', output/'u.fits', frequency_file, rm.get('phi_max'), rm.get('phi_step'))
