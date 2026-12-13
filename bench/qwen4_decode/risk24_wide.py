"""Pin R23's existing live advanced launcher to a separate lab ELF/config. No replay or fitting."""
import fcntl
import json
import os
import sys

from risk24 import ROOT, RD, ELF, CFG, MODES, RAW, r, exports

SOURCE = 'c23549ed4caee8074d4dc07dab361689306d358c'


def main():
    os.umask(0o077)
    mode, action = sys.argv[1:]
    assert __debug__ and mode in MODES and action in ('preflight', 'live')
    launch = RD/'pp-screen-r1/wide-rc23.py'
    assert r.sha(launch) == '5283eb7e23638a18f5bd429afaf87c88469764371f54ced2316ed16ab680f5fc'
    assert r.sha(RD/'swift12-hard/agentops/harness.py') == '177733a6821e9eddc5d1432e2f78fc793438f24e1a5e357746dd7baeaa38e9db'
    assert r.sha(RD/'swift12-hard/cpu/qualification.json') == '4b818cab2d978b3f9074a5e0d699f47f4b22d190dfb9edd7198b8ecb7ff6aa78'
    assert r.sha(ROOT/'build/strata') == ELF and r.sha(launch.parent/'four22.json') == CFG
    exports()
    lab = ROOT/('wide-'+mode)
    lab.mkdir(mode=0o700, exist_ok=True)
    cfg = json.loads((launch.parent/'four22.json').read_bytes())
    assert not any('RISK24' in k for k in cfg['env'])
    if mode != 'native':
        cfg['env']['STRATA_RISK24'] = mode
    # No changes to the original config, harness, task list, budgets, or sampling.
    conf = lab/'four22.json'
    if not conf.exists():
        with conf.open('x') as out:
            json.dump(cfg, out, sort_keys=True)
    assert json.loads(conf.read_bytes()) == cfg
    source = launch.read_text()
    edits = [("H=R/'pp-screen-r1'", 'H=Path('+repr(str(lab))+')'),
             ("ELF=R/'swift23-rc/build/strata'", 'ELF=Path('+repr(str(ROOT/'build/strata'))+')'),
             ('1e7bc8ce9bde788d7d107fcf1da9ea9f2855fdb06e585d7730f1ea7d0e8fd43f', ELF),
             ('17ef87b913254b3512f107ce7c7e1a654d4aceaf', SOURCE), (CFG, r.sha(conf))]
    if mode != 'native':
        weight = ROOT/(mode+'.bin')
        assert r.sha(weight) == RAW[mode]
        edits.append(('for src,dst in [', f"for src,dst in [(Path('{weight}'),'/pilot/frozen.bin'),"))
    for before, after in edits:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    sys.argv = [str(launch), conf.name]
    if action == 'live':
        assert os.path.samestat(os.fstat(8), (RD.parent/'gpu.lock').stat())
        fcntl.flock(8, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.argv.append('advanced')
    exec(compile(source, str(launch), 'exec'), {'__name__': '__main__', '__file__': str(launch)})


if __name__ == '__main__':
    main()
