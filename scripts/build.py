# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Build and exercise an installable ZIP in isolation. Requires Python 3.11+."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'face_sdf'
MANIFEST = 'blender_manifest.toml'


def check_archive(path):
    # The runtime is Python-only. Fail rather than accidentally include renders,
    # models, caches or a repository snapshot in the installable ZIP.
    expected = {MANIFEST, 'LICENSE'} | {p.name for p in SRC.glob('*.py')}
    with zipfile.ZipFile(path) as package:
        names = package.namelist()
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError(f'Unexpected ZIP entries: {names}')
        for name in expected:
            if package.read(name) != (SRC / name).read_bytes():
                raise ValueError(f'Packaged file differs from source: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--blender', default='blender', help='Blender 5.2 executable')
    args = parser.parse_args()
    exe = shutil.which(args.blender)
    if not exe:
        parser.error('Pass --blender with the path to the Blender 5.2 executable.')
    exe = str(Path(exe).resolve())
    with (SRC / MANIFEST).open('rb') as stream:
        info = tomllib.load(stream)
    name = f"{info['id']}-{info['version']}.zip"
    if (ROOT / 'LICENSE').read_bytes() != (SRC / 'LICENSE').read_bytes():
        raise ValueError('The repository and extension licenses differ.')
    if info['id'] != 'face_sdf' or Path(name).name != name:
        raise ValueError('Unexpected extension identifier or version.')

    with tempfile.TemporaryDirectory(prefix='face-sdf-check-') as tmp:
        scratch = Path(tmp)
        env = {k: v for k, v in os.environ.items() if not k.startswith('BLENDER_USER_')}
        env['BLENDER_USER_RESOURCES'] = str(scratch / 'profile')

        def run(*flags):
            subprocess.run([exe, '-b', '--disable-autoexec', *flags], env=env, cwd=scratch, check=True)

        def extension(*flags):
            run('--factory-startup', '--command', 'extension', *flags)

        archive = scratch / name
        extension('build', '--source-dir', str(SRC), '--output-filepath', str(archive))
        extension('validate', str(archive))
        check_archive(archive)
        extension('install-file', '-r', 'user_default', '-e', str(archive))
        # The second process must load the installed module, not the checkout.
        run('--python-exit-code', '1', '-P', str(ROOT / 'tests' / 'problem_uv.py'), '--', '--installed')
        target = ROOT / 'release' / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(archive, target)
    print('Built:', target)
    print('SHA256:', hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
