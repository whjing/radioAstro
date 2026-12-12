"""Unified radioastro command-line entry point."""
import argparse
import logging
from datetime import datetime
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog='radioastro')
    sub = parser.add_subparsers(dest='command', required=True)
    rm = sub.add_parser('rm3d-pipeline', help='Build matched cubes and run 3D RM synthesis')
    rm.add_argument('--config', required=True, type=Path)
    rm.add_argument('--action', choices=('cube','rmsynth','all'), default='all')
    rm.add_argument('--log-file', type=Path)
    report = sub.add_parser('beam-report', help='Plot restoring beams against frequency')
    report.add_argument('--pattern', required=True)
    report.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    log = logging.getLogger('radioastro')
    original_handlers = log.handlers[:]
    original_level, original_propagate = log.level, log.propagate
    for handler in original_handlers:
        log.removeHandler(handler)
    log.propagate = False
    log.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s | %(levelname)-8s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    log.addHandler(stream)
    try:
        if args.command == 'beam-report':
            from .image import beam_report
            beam_report(args.pattern, args.output)
            return 0
        import yaml
        path = args.config.expanduser().resolve()
        with path.open() as handle:
            cfg = yaml.safe_load(handle)
        directory = (path.parent / cfg.get('log_dir','../logs')).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        if args.log_file:
            logfile = args.log_file.expanduser().resolve()
            logfile.parent.mkdir(parents=True, exist_ok=True)
            handle = logfile.open('a')
        else:
            stem = f'radioastro_{args.action}_{datetime.now():%y%m%d%H%M%S}'
            counter = 0
            while True:
                logfile = directory / (stem + (f'_{counter:02d}' if counter else '') + '.log')
                try:
                    handle = logfile.open('x')
                    break
                except FileExistsError:
                    counter += 1
        handle.close()
        handler = logging.FileHandler(logfile, mode="a", encoding="utf-8")
        handler.setFormatter(formatter)
        log.addHandler(handler)
        log.info('Log file: %s', logfile)
        log.info('Action: %s; config: %s', args.action, path)
        from .rm3d_pipeline import run_pipeline
        run_pipeline(path, args.action)
        return 0
    except (Exception, KeyboardInterrupt):
        log.exception('Command failed')
        raise SystemExit(1)
    finally:
        for handler in log.handlers[:]:
            log.removeHandler(handler)
            handler.close()
        for handler in original_handlers:
            log.addHandler(handler)
        log.setLevel(original_level)
        log.propagate = original_propagate


if __name__ == "__main__":
    sys.exit(main())
