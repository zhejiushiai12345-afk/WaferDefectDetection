"""Read-only batch replay. Rebuild every report and table from the saved predictions."""
from pathlib import Path
import sys
import argparse

sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--development',metavar='RUN',help='只复核开发预检归档')
    g.add_argument('--formal',metavar='RUN',help='只复核已生成的正式归档，不读取原始数据')
    arg=p.parse_args()
    dev=arg.development is not None
    if dev:
        from dev_guard import install
        install()
    from archive_io import LEGACY_DEV, batch_path, verify_batch
    run=batch_path(dev,arg.development if dev else arg.formal)
    done=verify_batch(run,dev,legacy=dev and run.name==LEGACY_DEV)
    print('PASS',run.name,len(done['files']),'files, 36 jobs, 24 intervals, 4 paired tests')


if __name__=='__main__':
    main()
