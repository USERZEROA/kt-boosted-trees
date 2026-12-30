"""M11 post hoc coverage audit, for reading only. Start with m11_gen.py.

This excerpt shows the preflight and the separate SH118 join. Historical
inputs are private and are never supplied with the scripts. No command-line
entry point, manifest writer or statistical analysis is provided.

K denotes the authorized original study root. W denotes its archived
supplement directory. Paths below are relative to K as in the original
POSIX job, with its original file times, inode semantics and local time zone
(America/New_York). The historical job ID and five-character task prefix
come from independently authenticated job evidence. The first six columns
of fits.psv are job ID, task name, state, exit code, submission and end.
The original task generator, task files and timestamps must be independently
available. The projection in m11_gen.py cannot be used as that generator.

The pre phase checks the original manifest, default S4, nominations, task and
seed-zero identities against the archived supp_extra.json from supp_extra.py.
The join phase additionally requires seeds_default.json from the original
manifest procedure with its original cutoff and no extra entries. IEKT stays
on the default path. Only eligible missing CoKT paths are newly fingerprinted.
The original analysis included both the preflight and join. The public copy
compares the reconstructed objects to archived copies without writing files.
A successful comparison would only document coverage, never authorize replay.
"""
import datetime, hashlib, json
from pathlib import Path
from itertools import product

def check(ok, why):
    if not ok:
        raise SystemExit('停止，'+why)

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<21),b''):
            h.update(block)
    return h.hexdigest()

def load(p):
    return json.loads(Path(p).read_bytes())

def key(t):
    return t['id'],t['ds'],t['fold']

def keyed(lst):
    items={key(e):e for e in lst}
    check(len(items)==len(lst),'清单出现重复键')
    return items

def taskkey(t):
    return f"{t['model']}:s{t['seed']}", t['benchmark'],t['fold']

def inspect_archive(W, original_job, task_prefix, phase):
    K = Path.cwd()
    W = Path(W).resolve(strict=True)
    check(len(task_prefix)==5 and task_prefix.endswith('_'),'任务前缀必须来自原提交凭证')
    check(isinstance(original_job,str) and original_job.isdigit(),'缺少原作业号')
    base=Path('p5/prereg/p5x_manifest_seeds_20261214.json')
    binding=Path('p5/m11/m11_binding.json')
    dispatch=Path('ours_results/p5/analysis/dispatch_top2.json')
    orig=load(base)
    old,missing=keyed(orig['entries']),keyed(orig['missing'])
    check(len(old)==1200 and len(missing)==160 and not (old.keys() & missing.keys()),'原清单数量或交集')
    check(not orig['stop'] and orig['cutoff']=='2026-12-12 15:29:00','原清单有停止条件或截点异常')
    check(all(t['id'] in ('iekt:s1','iekt:s2','cokt:s1','cokt:s2') for t in missing.values()),'原缺格异常')
    b=load(binding)
    d=load(dispatch)
    s4=load('ours_results/p5/analysis/p5_s4.json')
    main=load('ours_results/p5/analysis_ext/p5x_x_seeds.json')
    check(s4['all_cells']['family']==main['registered_s4_recomputed'],'原 S4 与主表重现字段不同')
    check(main['_meta']['manifest_sha256']==sha(base) and main['_meta']['job']==original_job,'原主表绑定不符')
    check(b['dispatch']==sha(dispatch) and b['main_manifest_sha256']==sha('p5/prereg/p5x_manifest_main_20261214.json'),'提名或种子零清单变化')
    check(b['script_sha256']==sha('p5/m11/m11_gen.py'),'生成器变化')
    check(d['n_pairs']==len(d['pairs'])==11,'分派总数')
    pairs={(p['model'],p['benchmark']):p['versions'] for p in d['pairs'] if p['model'] in {'cokt','iekt'}}
    check(len(pairs)==8 and all('deep_only' in pair for pair in pairs.values()),'触发名单异常')
    expected={(f'{m}:s{s}',ds,k) for m,ds in pairs for s,k in product((1,2),range(5))}
    tasks={taskkey(t):t for t in b['tasks']}
    check(set(tasks)==expected and len(b['tasks'])==b['n_tasks']==80 and expected<=missing.keys(),'拒收原格替换、重复、未触发或不齐的任务')
    jobs=[x.split('|') for x in (W/'fits.psv').read_text().splitlines()]
    check(len(jobs)==80 and len({r[0] for r in jobs})==80 and all(r[2:4]==['COMPLETED','0:0'] for r in jobs),'拟合没有全部成功')
    jobmap={r[1]:r for r in jobs}
    check(set(jobmap)=={'t_'+t['task'][5:] for t in tasks.values()},'作业名和绑定不符')
    extra=keyed(load(W/'supp_extra.json'))
    check(set(extra)=={k for k in expected if k[0].startswith('cokt:')},'CoKT 补充路径名单异常')
    for id0,t in tasks.items():
        m,ds,k,s=t['model'],t['benchmark'],t['fold'],t['seed']
        zero=old[(m,ds,k)]
        check(t['panels']==pairs[m,ds] and t['dispatch_sha256']==b['dispatch'],'逐格提名不一致')
        check(t['seed0_path']==zero['path'] and t['seed0_sha256']==zero['sha256'],'种子零绑定异常')
        check(t['task']==f'{task_prefix}p5m11_{m}_{ds}_gt70_s{s}_f{k}' and sha(Path('p5/m11/tasks')/t['task'])==t['task_sha256'],'任务绑定异常')
        p=Path(t['expected_output'])
        check(str(p)==f'ours_results/p5/{m}_seeds/plugin_pred/{ds}_gt70_{m}_none_p5_s{s}_test_fold{k}.npy','路径不符')
        check(p.is_file() and p.resolve()==K/p and p.stat().st_size>0,'缺文件、无效路径或空文件 '+str(p))
        if m=='cokt':
            check(not Path(missing[id0]['path']).exists() and extra[id0]['path']==str(p),'存在 CoKT 原件或额外路径不符')
        else:
            check(missing[id0]['path']==str(p),'IEKT 路径不符')
        check(('all_cells' in t['panels'])==(m in s4['all_cells']['benchmarks'][ds]['seeded']),'提名与 S4 原面板不一致')
    for id0,t in missing.items():
        if id0 not in expected:
            check(not Path(t['path']).exists(),'存在未触发的原路径文件')
    check(len({Path(t['expected_output']).stat().st_ino for t in tasks.values()})==80,'补充文件重复')
    check(all(not (set(Path('ours_results/p5/'+m+'_seeds/plugin_pred').glob('*_test_fold*.npy')) -
                   {Path(t['expected_output']) for t in tasks.values() if t['model']==m}) for m in ('cokt','iekt')),'存在名单外的新输出')
    if phase=='pre':
        return
    check(phase=='join','未知动作')
    # 旧清单程序按原截点检查所有旧格。它只会在默认路径上发现新增 IEKT。
    raw=load(W/'seeds_default.json')
    check(not raw['stop'] and not raw['selection_notes'],'默认路径清单不能使用')
    for k in ('cutoff','kind','set','q','script_sha256','p5_compare_sha256','selection_from_stage2_files','latest_formal_mtime'):
        check(orig[k]==raw[k],'原清单字段变化 '+k)
    seen=keyed(raw['entries'])
    gaps=keyed(raw['missing'])
    check(set(seen)-set(old)==expected-set(extra) and len(seen)==1240,'默认路径新增文件异常')
    check(all(seen.get(k)==v for k,v in old.items()),'任一原文件变动即停')
    check(gaps=={k:v for k,v in missing.items() if k not in seen} and len(gaps)==120,'默认路径缺格异常')
    # SH118 的独立补充清单。新 CoKT 路径不属于 15:29 的原输入，不能以原格传给 --extra。
    supp=[]
    for id0,t in tasks.items():
        p=Path(t['expected_output'])
        if id0 in extra:
            st=p.stat()
            entry=dict(extra[id0],q=orig['q'],size=st.st_size,mtime_epoch=st.st_mtime,
                       mtime=datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds'),
                       sha256=sha(p),cutoff_applies=False)
            check(p.stat().st_mtime_ns==st.st_mtime_ns and p.stat().st_size==st.st_size,'哈希期间文件变化')
        else:
            entry=seen[id0]
        check(entry['kind']=='pred' and entry['path']==str(p) and not entry['cutoff_applies'],'补充文件角色异常')
        job=jobmap['t_'+t['task'][5:]]
        check(job[4]<=entry['mtime']<=job[5],'输出时间不在提交及结束之间 '+str(p))
        supp.append(dict(entry,sh118=dict(t,job=job[0],submitted=job[4],end=job[5])))
    rem=[v for k,v in missing.items() if k not in expected]
    A=[t['path'] for t in supp if 'all_cells' in t['sh118']['panels']]
    B=[t['path'] for t in supp if 'all_cells' not in t['sh118']['panels']]
    check(len(A)==60 and len(B)==20 and len(rem)==80,'面板覆盖异常')
    check(len(keyed(orig['entries']+supp))==1280 and len({e['path'] for e in orig['entries']+supp})==1280,'重复格或路径')
    audit={'规则':'追加 5c §2.2 戊 SH118，仅补入触发且原来缺失的格。没有更改原清单或截点。',
           '原清单':sha(base),'原始输入':len(old),'原始缺格':len(missing),'原路径复核清单':sha(W/'seeds_default.json'),
           '原路径缺格':len(gaps),'原路径已缺但由补充路径覆盖':len(extra),'补充绑定':sha(binding),
           '分派':sha(dispatch),'新增':len(supp),'全体面板新增':A,'仅深度面板新增':B,
           '未触发缺格':rem,'补充格':supp,'补充输入数':len(old)+len(supp),
           '说明':'本表按追加 4 §2.12b 及 SH118 在拟合结束后另建。触发、资格、截止规则已在分派前签署。'}
    check(load(W/'sh118.json')==audit,'SH118 归档与复核不一致')
    joined=dict(raw,entries=orig['entries']+supp,missing=rem,
                sh118={'source':sha(W/'sh118.json'),'base':sha(base),'supplement_only':True,
                       'base_entries':len(old),'binding_sha256':sha(binding),'dispatch_sha256':sha(dispatch)})
    check(load(W/'p5x_manifest_seeds_m11.json')==joined,'补充清单归档与复核不一致')
