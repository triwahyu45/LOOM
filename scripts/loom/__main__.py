"""Video-only LOOM command-line entry point."""
import argparse
from contextlib import nullcontext
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

from . import FORMAT, file_sha, read_json, write_json, write_jsonl


def _selection(value):
    try:
        a,b=(int(k) for k in value.split(':'))
        if 0<=a<b:
            return a,b
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected a zero-based, end-exclusive START:END')


def _budget(value):
    try:
        n=float(value)
        if n>=0 and math.isfinite(n) and n<2**40:
            return int(n*1024*1024)
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected nonnegative MiB')


def _dest(value, overwrite, ispack=False):
    path=Path(value).absolute()
    if path.is_symlink():
        raise ValueError('refusing symlink output')
    path=path.resolve()
    if path.exists():
        if not overwrite:
            raise FileExistsError(f'output already exists: {path}')
        if ispack and (not path.is_dir() or not (path/'manifest.json').is_file()
                           or read_json(path/'manifest.json').get('format')!=FORMAT):
            raise ValueError('--overwrite accepts only an existing valid LOOM pack directory')
        if not ispack and not path.is_file():
            raise ValueError('--overwrite accepts only an existing regular file')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def _stage(dst):
    return dst.with_name(f'.{dst.name}.loom-{uuid.uuid4().hex}')


def _install(stage,dst,overwrite):
    if not dst.exists():
        stage.rename(dst)
        return
    if not overwrite:
        raise FileExistsError(f'output already exists: {dst}')
    if not stage.is_dir():
        os.replace(stage,dst)
        return
    old=_stage(dst)
    dst.rename(old)
    try:
        stage.rename(dst)
    except BaseException:
        old.rename(dst)
        raise
    shutil.rmtree(old)


def _decompile(args):
    from . import layers,motion,probe,raster,residual
    src=probe.local_input(args.input)
    dst=_dest(args.output,args.overwrite,ispack=True)
    if dst==src or src.is_relative_to(dst):
        raise ValueError('output cannot contain or overwrite input')
    stage=_stage(dst); stage.mkdir()
    failure=None
    try:
        m,metadata=probe.source_facts(src,stage,args.frames)
        m['renderer']=raster.fingerprint(); m['mode']='graph'
        shots,rows=motion.build(src,stage,m,metadata)
        write_jsonl(stage/'t0'/'frames.jsonl',rows)
        layers.build(src,stage,m,shots,rows)
        write_json(stage/'manifest.json',m)
        if args.mode=='graph+exact':
            try:
                m['exact']=residual.encode(src,stage,m,rows,args.budget_mib)
                m['mode']='graph+exact'
            except residual.BudgetExceeded as exc:
                failure=str(exc)
                m['exact']={'status':'budget-exceeded','budgetBytes':args.budget_mib,'reason':failure}
        if file_sha(src)!=m['source']['sha256']:
            raise ValueError('input changed during compilation')
        m['storage']={'correctionBytes':m['exact'].get('bytes',0),
                      'modelBytes':sum(p.stat().st_size for p in (stage/'shots').rglob('*') if p.is_file())+(stage/'t1'/'shots.json').stat().st_size}
        write_json(stage/'manifest.json',m)
        _install(stage,dst,args.overwrite)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    if failure:
        raise ValueError(f'{failure}; non-exact graph kept at {dst}')
    print(f'{m["mode"]}: {m["selection"]["frameCount"]} frames -> {dst}')
    return 0


def _reconstruct(args):
    from .residual import reconstruct
    if args.out=='-':
        reconstruct(args.pack,args.mode,sys.stdout.buffer)
        return 0
    dst=_dest(args.out,args.overwrite); stage=_stage(dst)
    pack=Path(args.pack).resolve()
    if dst.is_relative_to(pack) and dst.relative_to(pack).parts[0] in {'t0','t1','t3','shots','manifest.json','INDEX.md'}:
        raise ValueError('output cannot overwrite pack internals')
    m=read_json(pack/'manifest.json')
    if dst.is_file() and file_sha(dst)==m['source']['sha256']:
        raise ValueError('output cannot overwrite a copy of the input video')
    try:
        with stage.open('xb') as fp:
            reconstruct(pack,args.mode,fp)
        _install(stage,dst,args.overwrite)
    finally:
        stage.unlink(missing_ok=True)
    print(f'{args.mode} -> {dst}')
    return 0


def _verify(args):
    from .verify import verify
    inp=nullcontext(sys.stdin.buffer) if args.reconstructed=='-' else Path(args.reconstructed).open('rb')
    with inp as fp:
        report=verify(args.pack,args.reference,fp)
    if not report['pass']:
        print(f'verify: FAIL ({report.get("error","native sample mismatch")})',file=sys.stderr)
        return 1
    print(f'verify: PASS; all frames of the selected slice ({report["frameCount"]}); max_err=0')
    return 0


def _restyle(args):
    from .verify import restyle
    dst=_dest(args.output,args.overwrite,ispack=True); stage=_stage(dst)
    pack=Path(args.pack).resolve()
    if dst==pack or dst.is_relative_to(pack) or pack.is_relative_to(dst):
        raise ValueError('restyle needs a separate output pack')
    try:
        restyle(pack,stage,args.layer,args.fill)
        _install(stage,dst,args.overwrite)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f'restyled {args.layer}; exact correction and proof removed -> {dst}')
    return 0


def _inspect(args):
    from .inspect import serve_pack
    serve_pack(args.pack,args.reference,port=args.port)
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(prog='python -m loom')
    s=p.add_subparsers(dest='command',required=True)
    d=s.add_parser('decompile'); d.add_argument('input'); d.add_argument('-o','--output',required=True)
    d.add_argument('--mode',choices=('graph','graph+exact'),default='graph'); d.add_argument('--frames',type=_selection)
    d.add_argument('--budget-mib',type=_budget,default=512*1024*1024); d.add_argument('--overwrite',action='store_true')
    d.set_defaults(handler=_decompile)
    r=s.add_parser('reconstruct'); r.add_argument('pack'); r.add_argument('--mode',choices=('exact','layers'),required=True)
    r.add_argument('--out',required=True); r.add_argument('--overwrite',action='store_true'); r.set_defaults(handler=_reconstruct)
    v=s.add_parser('verify'); v.add_argument('pack'); v.add_argument('--reference',required=True)
    v.add_argument('--reconstructed',required=True); v.add_argument('--all',action='store_true'); v.set_defaults(handler=_verify)
    e=s.add_parser('restyle'); e.add_argument('pack'); e.add_argument('--layer',required=True); e.add_argument('--fill',required=True)
    e.add_argument('-o','--output',required=True); e.add_argument('--overwrite',action='store_true'); e.set_defaults(handler=_restyle)
    i=s.add_parser('inspect'); i.add_argument('pack'); i.add_argument('--reference'); i.add_argument('--port',type=int,default=0)
    i.set_defaults(handler=_inspect)
    args=p.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'loom {args.command}: {exc}',file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__=='__main__':
    raise SystemExit(main())
