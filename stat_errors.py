#!/usr/bin/env python3
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

EXCEPTION = re.compile(r'^\s*((?:[\w.]+\.)?\w*(?:Error|Exception|Interrupt|Exit)|Exception):\s*(.*)$', re.M)


def read_log(path):
    return path.read_text(encoding='utf-8', errors='replace') if path.is_file() else ''


def classify(log):
    matches = EXCEPTION.findall(log)
    if matches:
        kind, message = matches[-1]
        return kind, message.strip()
    for pattern, kind in [
        (r'out of memory|cannot allocate memory|bad_alloc', 'OutOfMemory'),
        (r'timed?\s*out|timeout', 'Timeout'),
        (r'segmentation fault|EXCEPTION_ACCESS_VIOLATION', 'BlenderCrash'),
        (r'rate limit|too many requests|\b429\b', 'RateLimit'),
        (r'killed|SIGKILL', 'ProcessKilled'),
    ]:
        match = re.search(pattern, log, re.I)
        if match:
            return kind, match.group(0)
    if not log.strip():
        return 'MissingLog', 'No usable error log'
    return 'UnknownError', 'No recognized exception in log'


def normalize(message):
    message = re.sub(r'0x[0-9a-fA-F]+', '<address>', message)
    message = re.sub(r'\b\d+(?:\.\d+)?\b', '<n>', message)
    return message


def rendered(path):
    return path.is_file() and path.stat().st_size > 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--iterations', type=int, default=2)
    parser.add_argument('--top', type=int, default=30)
    parser.add_argument('--examples', type=int, default=3)
    parser.add_argument('--csv', type=Path, default=None)
    args = parser.parse_args()
    if not args.input.is_dir() or args.iterations < 1:
        parser.error('Input must be a directory and iterations must be positive')
    rows = []
    images = Counter()
    attempts = Counter()
    groups = defaultdict(list)
    for image in sorted(args.input.iterdir()):
        if not image.is_dir():
            continue
        dirs = sorted(p for p in image.glob('iter_*') if p.is_dir())
        if not dirs and not any((image / name).exists() for name in ('batch.log', 'error.log', 'original.png', 'outputs.json')):
            continue
        success = 0
        for folder in dirs:
            if rendered(folder / 'render.png'):
                success += 1
                attempts['successful'] += 1
                continue
            attempts['failed'] += 1
            log_path = folder / 'blender.log'
            log = read_log(log_path)
            if not log.strip():
                # Avoid attributing another iteration's traceback to this one.
                log_path = folder / 'error.log'
                log = read_log(log_path)
            kind, message = classify(log)
            row = dict(image=image.name, iteration=folder.name, error_type=kind,
                       message=message, directory=str(folder), log=str(log_path) if log_path.is_file() else '')
            rows.append(row)
            groups[(kind, normalize(message))].append(row)
        if not dirs:
            log_path = image / 'error.log'
            if not log_path.is_file():
                log_path = image / 'batch.log'
            kind, message = classify(read_log(log_path))
            row = dict(image=image.name, iteration='not_started', error_type=kind,
                       message=message, directory=str(image), log=str(log_path) if log_path.is_file() else '')
            rows.append(row)
            groups[(kind, normalize(message))].append(row)
        images['fully successful' if success >= args.iterations else 'partially successful' if success else 'completely failed'] += 1
    print(f'Images: {sum(images.values())}')
    for key in ('fully successful', 'partially successful', 'completely failed'):
        print(f'  {key}: {images[key]}')
    print(f'Iterations found: {sum(attempts.values())}')
    print(f'  successful: {attempts["successful"]}\n  failed: {attempts["failed"]}')
    print(f'Images with no iteration directory: {sum(r["iteration"] == "not_started" for r in rows)}')
    print('\nError types:')
    for kind, count in Counter(r['error_type'] for r in rows).most_common():
        print(f'  {count:5d}  {kind}')
    print('\nTypical error messages:')
    for (kind, message), items in sorted(groups.items(), key=lambda kv: -len(kv[1]))[:args.top]:
        print(f'\n[{len(items)}] {kind}: {message}')
        for row in items[:args.examples]:
            print(f'    {row["directory"]}')
    output = args.csv or args.input / 'error_statistics.csv'
    with output.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'iteration', 'error_type', 'message', 'directory', 'log'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'\nCSV report: {output}')


if __name__ == '__main__':
    main()
