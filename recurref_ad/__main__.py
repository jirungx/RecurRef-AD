import argparse
from pathlib import Path

from .data import ESAArchive, frozen_spec
from .experiment import run


def main():
    parser = argparse.ArgumentParser(description='Reproduce RecurRef-AD on ESA-ADB v2.')
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('verify-data', 'reproduce'):
        task = commands.add_parser(command)
        task.add_argument('--mission', choices=['m1', 'm2', 'both'], required=True)
        paths = task.add_mutually_exclusive_group(required=True)
        paths.add_argument('--data-dir', type=Path, help='Folder containing the official Mission ZIPs.')
        paths.add_argument('--archive', type=Path, help='Path to one official Mission ZIP.')
        if command == 'reproduce':
            task.add_argument('--out', required=True, type=Path)
            task.add_argument('--workers', type=int, default=1)
            task.add_argument('--ablation', action='store_true')
            task.add_argument('--channels', nargs='+', help='Optional smoke run on selected target channels.')
    args = parser.parse_args()
    if args.archive and args.mission == 'both':
        parser.error('--archive requires a single mission')
    if args.command == 'reproduce' and args.workers < 1:
        parser.error('--workers must be positive')
    for mission in ('m1', 'm2') if args.mission == 'both' else (args.mission,):
        spec = frozen_spec(mission)
        archive = args.archive or args.data_dir/spec['archive_name']
        if args.command == 'verify-data':
            with ESAArchive(archive, spec):
                print(f'{mission}: verified {archive}')
        else:
            run(mission, archive, args.out/mission, args.workers,
                ablation=args.ablation, channels=args.channels)


if __name__ == '__main__':
    main()
