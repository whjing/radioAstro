"""Logged execution of external radio-astronomy tasks."""
import logging
import shutil
import subprocess
import shlex


def require_commands(*commands):
    missing = [c for c in commands if shutil.which(c) is None]
    if missing:
        raise RuntimeError('Required commands are unavailable: ' + ', '.join(missing))


def run(command, *, cwd=None):
    log = logging.getLogger('radioastro')
    log.info('$ %s', shlex.join([str(c) for c in command]))
    lines = []
    with subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', bufsize=1) as process:
        for line in process.stdout:
            lines.append(line)
            log.info('%s', line.rstrip())
        result = process.wait()
    if result:
        raise subprocess.CalledProcessError(result, command, output=''.join(lines))
    return ''.join(lines)
