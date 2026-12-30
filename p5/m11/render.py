"""M11 archival table reconstruction only. Start with m11_gen.py.

No estimator, fitter, scheduler or registered analysis is called. This is
a post hoc coverage check and transcription of two pre-existing summaries.
The robust fixed-fit count intersects the two undefined-draw treatments.
Keep the original family and the supplementary family side by side. Report
the unavailable two-level SH66 estimates as n/a.

For an authorized table-only reconstruction, use the build_table function
with absolute paths K (private archive root), W (archived supplement under
K) and T (a fresh private output folder under K), in a separate CPU batch.
Use Python 3.10+ in UTF-8 mode with assertions. Keep the script root outside
K. No standalone command or data-free entry point is exposed. The historical
job and script identities must be verified independently. The pinned digest
of the archived supplement replaces the site-specific job number check.

Inputs under K
  ours_results/p5/analysis/p5_s4.json
  ours_results/p5/analysis_ext/{p5x_x_seeds,p5x_inputs_x_seeds}.json
  Original scripts and protocol documents listed in the source loop below,
  seed manifest and binding. Keep their original bytes separate from this tree.
Inputs under W
  p5x_manifest_seeds_m11.json, sh118.json and the archived result/ pair
  with the same filenames as the analysis_ext pair above.
The read inventories contain private file metadata. No prediction files
are opened here. Outputs under T are audit.json and seed_supplement.tex.
The latter uses self-contained macros and is included once in the document
body. Retain the source digests and keep private provenance out of publication.
"""
from pathlib import Path
from collections import Counter
import hashlib, json, os, string, re, sys
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from layout import TEMPLATE, finalize

ARCHIVE_SHA256 = "e075c643318b4c661c0259b08708657bb69aa7e828f4b9e0024bc8c1bcf66bd0"


def build_table(K, W, T):
    if not __debug__ or not all(Path(p).is_absolute() for p in (K, W, T)):
        raise RuntimeError("Use absolute paths with assertions enabled")
    K, W, T = (Path(p).resolve() for p in (K, W, T))
    code = SRC.parents[1]
    if code == K or code in K.parents or K in code.parents:
        raise ValueError("Keep the archive outside the source tree")
    if K not in W.parents or K not in T.parents or W == T or W in T.parents:
        raise ValueError("Use separate private directories below the archive root")
    os.umask(0o077)
    T.mkdir(exist_ok=False)
    A=K/'ours_results/p5/analysis'
    X=K/'ours_results/p5/analysis_ext'
    Y=W/'result'
    def load(p):
        return json.loads(p.read_bytes())
    def sha(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    def write(n,t):
        with (T/n).open('x',encoding='utf8') as f:
            f.write(t)
    def check(x,s):
        if not x:
            raise SystemExit(s)
    s4=load(A/'p5_s4.json')
    original=load(X/'p5x_x_seeds.json')
    supp=load(Y/'p5x_x_seeds.json')
    base=load(K/'p5/prereg/p5x_manifest_seeds_20261214.json')
    man=load(W/'p5x_manifest_seeds_m11.json')
    panel=load(W/'sh118.json')
    me=supp['_meta']
    check(sha(Y/'p5x_x_seeds.json')==ARCHIVE_SHA256 and me['B']==2000 and me['q']=='70' and me['analysis']=='x_seeds','补充作业或设置异常')
    check(me['manifest_sha256']==sha(W/'p5x_manifest_seeds_m11.json') and me['gate']==original['_meta']['gate'],'输入或门禁变动')
    check(all(me[k]==original['_meta'][k]==man[k] for k in ('script_sha256','p5_compare_sha256')),'脚本变动')
    check(me['script_sha256']==sha(K/'p5/p5_ext.py') and me['p5_compare_sha256']==sha(K/'p5/p5_compare.py'),'原始分析脚本不匹配')
    check(s4['all_cells']['family']==original['registered_s4_recomputed'],'原 S4 不同')
    check(all(supp[k]==original[k] for k in ('col1_11opp_seed0','col2_top2_seed0')),'种子零两列发生变化')
    check(man['entries'][:len(base['entries'])]==base['entries'] and not man['stop'],'未保留原件')
    def reads(folder,listing):
        rows=load(folder/'p5x_inputs_x_seeds.json')
        lookup={r['path']:r for r in listing['entries']}
        for r in rows:
            e=lookup[r['file']]
            check(all(e[k]==r[k] for k in ('sha256','size','fold','id','mtime')),'实读与清单不一致')
        files={r['file'] for r in rows}
        check(len(files)==len(rows),'重复读取')
        return files
    old=reads(X,base)
    new=reads(Y,man)
    used=set(panel['全体面板新增'])
    onlyb=set(panel['仅深度面板新增'])
    check(len(used)==60 and len(onlyb)==20 and not new & onlyb,'面板绑定不符')
    check(new==old|used and not old & used,'实际新增与全体面板不同')
    def inventory(m):
        return {(e['ds'],e['id'],e['fold']):e['path'] for e in m['entries']}
    def complete(inv,ds,noms):
        req=['probe']+noms
        ids=req+[f'{m}:s{s}' for m in req if m!='bestlrplus' for s in (1,2)]
        return [k for k in range(5) if all((ds,i,k) in inv for i in ids)]
    inv0,inv1=inventory(base),inventory(man)
    alias={'assist2017':'AS17','algebra2005':'ALG05','assist2009':'AS09','nips_task34':'NIPS34','ednet':'EDNET','assist2012':'AS12','bridge2algebra2006':'BRI06','xes3g5m':'XES'}
    models={'akt':'AKT','simplekt':'simpleKT','sparsekt':'sparseKT','qdkt':'qDKT','dkt':'DKT',
            'sakt':'SAKT','dtransformer':'DTransformer','qdktb':'qdktb','cokt':'CoKT','iekt':'IEKT','bestlrplus':'BLR'}
    keys=['col1_11opp_seed0','col2_top2_seed0','col3_top2_seeds012','sh29_seed1','sh29_seed2','sh29_both','sh66_seed_resampled']
    versions=['fixed_drop','fixed_unfav','two_drop','two_unfav']
    checks={'说明':'post hoc 凭证核对与排版，未重算统计。','原实读':len(old),'补充表实读':len(new),'新增实读':len(used),
            '仅深度面板未读':len(onlyb),'原输入原样保留':True,'两种种子零对照逐字段相同':True,'面板':{},'原表':{},'补充表':{}}
    for name,r in [('原表',original),('补充表',supp)]:
        checks[name]['S4']=r['registered_s4_recomputed']
        for k in keys:
            v=r[k]
            check(v['n_items']==len(alias) and v['alpha']==0.05,'分母或门槛改变')
            checks[name][k]={'稳健固定拟合':v['robust_fixed'],'固定与两层差异标记':v['divergent_fixed_vs_two'],
                           '各版本':{z:{a:v['versions'][z][a] for a in ('n_pass','pass','mc_flip_possible')} for z in versions}}
            check(set(v['robust_fixed'])==set(v['versions']['fixed_drop']['pass'])&set(v['versions']['fixed_unfav']['pass']),'稳健计数不符')
        for z in versions[2:]:
            v=r['sh66_seed_resampled']['versions'][z]
            check(v['n_pass']==0 and set(v['p'].values())=={1.0},'SH66 占位与代码不符')
    for ds in alias:
        d=s4['all_cells']['benchmarks'][ds]
        noms=d['seeded'][1:]
        if len(noms)==1:
            noms=noms+['bestlrplus']
        check(len(noms)==2 and 'probe' not in noms,'提名异常')
        f0,f1=complete(inv0,ds,noms),complete(inv1,ds,noms)
        check((len(f0)==5)==d['complete'] and len(f0) in (0,5) and len(f1)==5,'配对折数异常')
        check(all(inv1[(ds,m+':s'+str(z),k)] in new for m in ['probe']+noms if m!='bestlrplus' for k in f1 for z in (1,2)),'提名种子缺少读取凭证')
        checks['面板'][ds]={'对手':noms,'原配对折':f0,'补充配对折':f1,'原缺的入围者':[m for m,v in d['opponents'].items() if not v['complete']],
                          '补充联合固定拟合两种处理的Holm值':[supp['sh29_both']['versions'][z]['p_holm'][ds] for z in versions[:2]]}
    check(not supp['registered_s4_recomputed']['incomplete'],'补充 S4 仍有未配对的基准')
    checks['未触发缺格']={m:dict(Counter(e['ds'] for e in man['missing'] if e['id'].startswith(m+':'))) for m in ('cokt','iekt')}
    write('audit.json',json.dumps(checks,ensure_ascii=False,indent=1)+'\n')
    tex=['% Standalone table. Input once in the document body. No external macro file is needed.',
         '% Sources below are SHA-256 digests of the original bytes. Paths are relative to the study root.',
         '% S4 nominees and signed family, original and supplementary x_seeds families and their verified read lists,',
         '% protocol identifiers, analysis constants, manifest coverage and the post hoc transcription audit.']
    for p in [A/'p5_s4.json',X/'p5x_x_seeds.json',X/'p5x_inputs_x_seeds.json',Y/'p5x_x_seeds.json',Y/'p5x_inputs_x_seeds.json',
              K/'p5/prereg/p5x_manifest_seeds_20261214.json',W/'p5x_manifest_seeds_m11.json',W/'sh118.json',K/'p5/m11/m11_binding.json',
              K/'p5/prereg/prereg_paper5_append4_20261212.md',K/'p5/prereg/prereg_paper5_append5c_20261213.md',K/'p5/prereg/prereg_paper5_append5_20261212.md',
              K/'p5/prereg/plan_p5_7bd05d9c_attachment_append4.md',K/'p5/p5_compare.py',K/'p5/p5_ext.py',T/'audit.json']:
        tex.append('% '+str(p.relative_to(K))+' SHA-256 '+sha(p))
    def macro(n,v):
        tex.append(r'\newcommand{\MSeed'+n+'}{'+str(v)+'}')
        return r'\MSeed'+n+'{}'
    tex.append('% Protocol and input constants. Dataset labels use manuscript abbreviations.')
    for n,v in [('Total',len(alias)),('Full',len(s4['all_cells']['benchmarks']['assist2017']['opponents'])),('Zero',0),('First',1),('Second',2),
                ('Folds',5),('Draws',f"{me['B']:,}"),('Alpha',original['sh29_both']['alpha']),('Reg','S4'),('Extension','M11'),
                ('Match','SH18'),('Joint','SH29'),('Redraw','SH66'),('Rule','SH118'),('Fits',panel['新增']),('Used',len(used)),('Deep',len(onlyb)),('Absent',len(man['missing']))]:
        macro(n,v)
    tex.append('% Table layout only.')
    macro('Cols',3)
    macro('Sep','0.25em')
    for name,r in [('Main',original),('Supp',supp)]:
        tex.append('% '+name+' S4 = registered_s4_recomputed.n_wins. Joint = sh29_both.n_robust_fixed.')
        macro(name+'S',r['registered_s4_recomputed']['n_wins'])
        macro(name+'Joint',r['sh29_both']['n_robust_fixed'])
        macro(name+'Complete',len(alias)-len(r['registered_s4_recomputed']['incomplete']))
    labels=[r'All \MSeedFull{}, seed \MSeedZero{}',r'Nominees, seed \MSeedZero{}',r'Nominees, seeds \MSeedZero{}--\MSeedSecond{}',
            r'Seed \MSeedFirst{} alone',r'Seed \MSeedSecond{} alone',r'Joint test (\MSeedJoint{})',r'Seed redraw (\MSeedRedraw{})']
    upper=[]
    for i,k in enumerate(keys):
        row=[labels[i]]
        tex.append('% '+k+' = versions.{fixed,two}_{drop,unfav}.n_pass and n_robust_fixed.')
        for name,r in [('Main',original),('Supp',supp)]:
            fam=r[k]
            tag=name+string.ascii_uppercase[i]+'Row'
            fx,fu,tw,tu=[fam['versions'][z]['n_pass'] for z in versions]
            row+=[macro(tag+'Fixed',f'{fx}/{fu}'),
                  (r'\MSeed'+name+'Joint{}' if k=='sh29_both' else macro(tag+'Robust',fam['n_robust_fixed'])),
                  ('n/a' if k=='sh66_seed_resampled' else macro(tag+'Two',f'{tw}/{tu}'))]
        upper.append(' & '.join(row)+r' \\')
    tex.append('% The panel below reports original/supplemental matched folds and classifications. Adjusted p values are rounded to four decimals.')
    lower=[]
    for i,(ds,d) in enumerate(checks['面板'].items()):
        tag='Bench'+string.ascii_uppercase[i]
        tex.append('% '+ds+' = S4.seeded, SH118 read coverage, registered_s4_recomputed.wins and sh29_both (robust_fixed, fixed_drop/unfav p_holm).')
        def status(r,s):
            if ds in r['registered_s4_recomputed']['incomplete']:
                return 'M'
            return 'Y' if ds in (r['registered_s4_recomputed']['wins'] if s=='s' else r['sh29_both']['robust_fixed']) else 'N'
        def pair(s):
            return '/'.join(status(r,s) for r in (original,supp))
        row=[macro(tag,alias[ds]),' + '.join(models[m] for m in d['对手']),
             macro(tag+'Folds',str(len(d['原配对折']))+'/'+str(len(d['补充配对折']))),
             macro(tag+'Reg',pair('s')),macro(tag+'Joint',pair('j')),
             macro(tag+'P','/'.join(f'{x:.4f}' for x in d['补充联合固定拟合两种处理的Holm值']))]
        lower.append(' & '.join(row)+r' \\')
    template=TEMPLATE
    check(not re.search(r'[0-9]',template),'表体不能手写数字')
    body=template.replace('%%UPPER%%','\n'.join(upper)).replace('%%LOWER%%','\n'.join(lower))
    check(not re.search(r'[0-9]',body.split(r'\begin{table*}')[1]),'表体存在裸数字')
    for script in (Path(__file__), SRC/'layout.py'):
        tex.append('% Public renderer '+script.name+' SHA-256 '+sha(script))
    write('seed_supplement.tex',finalize('\n'.join(tex)+'\n'+body))
