"""One guard-owned adapter session, private UNIX endpoints. No production key."""
import argparse
import asyncio
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from aiohttp import web

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from serve.agnes.server import application


async def session(stem,draft):
    if not os.getenv('STRATA_PROGRESS') or not re.fullmatch('[a-z0-9-]{1,22}',stem):
        raise ValueError('guarded job and short lab name required')
    private=Path('scratch')/stem
    private.mkdir(mode=0o700)
    done=asyncio.get_running_loop().create_future()
    busy=False
    async def control(reader,writer):
        nonlocal busy
        if busy:
            writer.close()
            return
        busy=True
        runner=None
        try:
            buf=await asyncio.wait_for(reader.readline(),30)
            if not re.fullmatch(b'[a-f0-9]{64}\n',buf): raise ValueError('lab handshake')
            args=SimpleNamespace(engine=ROOT/'native/strata-agnes',weights=Path('/home/radneon/models/agnes-a3'),
                                 tokenizer=None,ctx=500000,admission=128000,draft=draft,lock_host=False)
            runner=web.AppRunner(application(args,buf.strip().decode()),access_log=None)
            await runner.setup()
            site=web.UnixSite(runner,str(private/'http'))
            await site.start()
            writer.write(b'ready\n'); await writer.drain()
            result=await reader.readline()
            if result!=b'done\n': raise RuntimeError('lab disconnected')
            await runner.cleanup(); runner=None
            done.set_result(None)
        except Exception as exc:
            if runner: await runner.cleanup()
            if not done.done(): done.set_exception(exc)
        finally:
            writer.close()
    try:
        async with await asyncio.start_unix_server(control,path=private/'ctl') as server:
            with open(os.environ['STRATA_PROGRESS'],'a') as f: print('control socket ready',file=f)
            await asyncio.wait_for(done,7200)
    finally:
        for name in ['http','ctl']: (private/name).unlink(missing_ok=True)
        private.rmdir()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stem');p.add_argument('draft',type=int,choices=range(8))
    a=p.parse_args();os.umask(0o077)
    asyncio.run(session(a.stem,a.draft))
