"""Install pinned, checksum-verified ncnn binaries for the three mobile builds."""
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import plistlib
import shutil
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RELEASE = '20261020'
ASSETS = {
    'android': ('android', '62a9edb493ceb42a5c9cbf2d3a79b3f44bff06c625134ffb64d183dcc42c25fc'),
    'harmonyos': ('harmonyos', 'e69e804f6161e15be07cbc1087b4486b671cc89319250883abbb4430e70ddad4'),
    'apple': ('apple', '41af7d66273c2884602334c36d47a700e29c17cf8fed9499a27de47ccbe759e6'),
}
PHONE_ABIS = {
    'android': {'arm64-v8a', 'armeabi-v7a', 'x86_64'},
    'harmonyos': {'arm64-v8a', 'x86_64'},
}


def copy(archive, name, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(name) as upstream, destination.open('wb') as target:
        shutil.copyfileobj(upstream, target)


def android_or_harmony(archive, name):
    destination = ROOT / 'vendor' / ('ohos' if name == 'harmonyos' else name)
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if item.is_dir() or len(path.parts) < 4 or path.parts[1] not in PHONE_ABIS[name]:
            continue
        if path.parts[2] == 'include' or path.suffix == '.a' or 'cmake' in path.parts:
            copy(archive, item, destination.joinpath(*path.parts[1:]))


def apple(archive):
    for name in ('ncnn', 'openmp'):
        package = name + '.xcframework'
        root = ROOT / 'ios' / 'Vendor' / package
        source_info = plistlib.loads(archive.read(package + '/Info.plist'))
        info = {'CFBundlePackageType': 'XFWK', 'XCFrameworkFormatVersion': '1.0',
                'AvailableLibraries': []}
        for library in source_info['AvailableLibraries']:
            if library['SupportedPlatform'] != 'ios' or library.get('SupportedPlatformVariant') == 'maccatalyst':
                continue
            identifier = library['LibraryIdentifier']
            build = f'{package}/{identifier}/'
            binary_path = build + library['BinaryPath']
            lib = 'lib' + name + '.a'
            with archive.open(binary_path) as source:
                if source.read(8) not in (b'!<arch>\n', bytes.fromhex('cafebabe00000002')):
                    raise ValueError(f'Expected a static library, found {binary_path}')
            copy(archive, binary_path, root / identifier / lib)
            headers = build + name + '.framework/Versions/A/Headers/'
            for item in archive.infolist():
                if not item.is_dir() and item.filename.startswith(headers):
                    path = item.filename.removeprefix(headers)
                    relative = Path(path.removeprefix('ncnn/') if name == 'ncnn' else path)
                    copy(archive, item, root / identifier / 'Headers' / relative)
            entry = {key: value for key, value in library.items() if key not in ('BinaryPath', 'LibraryPath')}
            entry.update(LibraryPath=lib, HeadersPath='Headers')
            info['AvailableLibraries'].append(entry)
        with (root / 'Info.plist').open('wb') as target:
            plistlib.dump(info, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', required=True, type=Path, help='Download/cache directory.')
    args = parser.parse_args()
    args.archives.mkdir(parents=True, exist_ok=True)
    for name, (asset, expected) in ASSETS.items():
        archive_path = args.archives / (name + '.zip')
        if not archive_path.is_file():
            url = f'https://github.com/Tencent/ncnn/releases/download/{RELEASE}/ncnn-{RELEASE}-{asset}.zip'
            temporary = archive_path.with_suffix('.download')
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(archive_path)
        with archive_path.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise ValueError(f'Unexpected checksum for {archive_path}')
        with zipfile.ZipFile(archive_path) as archive:
            apple(archive) if name == 'apple' else android_or_harmony(archive, name)
        print(f'{name}: vendor libraries installed')


if __name__ == '__main__':
    main()
