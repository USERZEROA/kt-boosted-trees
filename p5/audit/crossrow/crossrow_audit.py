"""Post hoc CoKT history audit for the global-timeline comparison.

Run with --self-test for a deterministic check using generated small layouts.
With --aggregate, stdin is a JSON object with optional fields "counts" and
"panel". No individual-level records, cache entries or saved model are used.
"counts" accepts the keyword arguments of bounds(). "panel" accepts the
keyword arguments of omit(). AUC values are in points on the 0 to 100 scale.
Outputs are outer bounds and descriptive comparisons, not new tests.
"""
import argparse
import itertools
import json
import math
import sys


def require(ok):
    if not ok:
        raise ValueError("inconsistent aggregate or failed invariant")


def ceil_div(x, y):
    return -(-x // y)


def root_bound(y, c):
    """Smallest integer e >= 0 with e^2 + c e >= y."""
    if y <= 0:
        return 0
    z = (math.isqrt(c*c + 4*y) - c) // 2
    return z + int(z*(z+c) < y)


def recover_q(scored, effective):
    """Invert one unrounded binary64 division only when the integer is unique."""
    require(type(scored) is int and 0 < scored**2 < 2**53)
    require(math.isfinite(effective) and effective >= 1)
    square = scored**2
    q = int(round(square / effective))
    require(scored <= q <= square and square/q == effective)
    require((q == 1 or square/(q-1) != effective) and square/(q+1) != effective)
    return q


def rank_groups(u, ge_window, quartiles, row, window, long_before):
    """Aggregate rank intervals for a lower bound on pre-cutoff history.

    A lower bound from distinct items and one from event counts hold for
    order statistics of counts. They need not describe the same people.
    """
    steps = {0: 0, u: 0}

    def add(j, value):
        steps[j] = max(steps.get(j, 0), value)
    add(u-ge_window, window)
    if quartiles is not None:
        require(len(quartiles) == 5 and list(quartiles) == sorted(quartiles))
        for i, value in enumerate(quartiles):
            require(0 <= value and value*4 == int(value*4))
            add(ceil_div((u-1)*i, 4), math.ceil(value))
    if long_before is not None:
        add(u-long_before, row+1)
    g, last = 0, 0
    for j in sorted(steps):
        if j > last:
            yield j - last, g
        last, g = j, max(g, steps[j])


def bounds(rows, users, active, scored, before, q, ge_window=0,
           quartiles=None, long_before=None, long_after=None,
           row=200, window=50, minimum=3):
    """Count distinct positions once across fitted folds.

    rows/users are all retained test rows/learners. active and scored
    count learners and keys meeting the cutoff. before counts eligible
    noninitial positions before the cutoff. q is the integer sum of squares
    of per-learner scored counts. ge_window counts test learners with at
    least window distinct pre-cutoff items. quartiles include both extremes
    and use linear interpolation. Optional long_before and long_after count
    learners with a (row+1)th event, split by whether that event is before
    the cutoff in time order. Omit the pair when those counts are unknown.

    Assumptions: nonoverlapping left-packed rows, retained length at least
    minimum, nonterminal rows full, and all valid noninitial slots eligible.
    The suffix result additionally requires post-cutoff membership to form
    a suffix in each learner's file order. No such order is assumed for
    the basic bounds. Neither result bounds the effect of reindexing donors.
    """
    require(all(type(x) is int for x in (rows,users,active,scored,before,q,
                                         ge_window,row,window,minimum)))
    u, l, s, c = users, active, scored, rows-users
    a, b, m = row-1, window-1, minimum-1
    require(1 <= m <= b < a and 0 < l <= u <= rows and 0 <= ge_window <= u)
    require(l <= s and before >= 0 and a*c + m*u <= s+before <= rows*a)
    require(s*s <= l*q and q <= (s-l+1)**2+l-1 and q%2 == s%2)
    require((long_before is None) == (long_after is None))
    if long_before is not None:
        require(all(type(x) is int and x >= 0 for x in (long_before,long_after)))
        require(long_before+long_after <= min(u,c))
    t = a-b
    # E = sum (n-a)+. Q <= a S + a E + E^2.
    excess = max(0, s-a*l, root_bound(q-a*s, a))
    long_min = int(excess > 0)
    if s > a*l:
        long_min = max(long_min, ceil_div((s-a*l)**2, q-2*a*s+a*a*l))
    p0 = max(0, excess, m*c-before)
    d0 = max(0, p0-t*c, m*c-before)
    p1, d1 = min(s,a*c), min(s,b*c)
    h0 = max(long_min, int(p0 > 0))
    h1 = min(l,c,p1)
    basic = dict(later=[p0,p1], later_users=[h0,h1], direct=[d0,d1],
                 direct_users=[int(d0>0), min(l,c,d1)])
    base_suf_lo = max(d0, ceil_div(b*excess, a))
    base_suf_hi = min(d1,(b*s+b*t*l)//a)
    basic_suffix = dict(later=[p0,p1], later_users=[h0,h1],
                        direct=[base_suf_lo,base_suf_hi],
                        direct_users=[max(long_min,int(base_suf_lo>0)), min(l,c,base_suf_hi)])
    # Bound the number of multi-row learners and available first-row slots.
    multi_lo, extra, pre_blocks, capacity, remaining = int(c>0), 0, 0, 0, l
    many = 0
    for n,g in rank_groups(u, ge_window, quartiles, row, window, long_before):
        many += n*(g>row)
        extra += n*max(0,ceil_div(g,row)-2)
        pre_blocks += n*max(0,(g-window)//row)
        capacity += min(n,remaining)*max(0,row-max(1,g))
        remaining -= min(n,remaining)
    multi_lo = max(multi_lo, many)
    multi_hi = min(u,c-extra)
    if long_after is not None:
        require(multi_lo <= long_before+long_after <= multi_hi)
        multi_lo = multi_hi = long_before+long_after
    require(multi_lo <= multi_hi)
    entire_lo = b*(c-multi_hi)+m*multi_hi
    p0 = max(p0, entire_lo-before)
    d0 = max(d0, p0-t*c, entire_lo-before)
    general = dict(later=[p0,p1], later_users=[max(long_min,int(p0>0)),min(h1,multi_hi)],
                   direct=[d0,d1], direct_users=[int(d0>0), min(multi_hi,l,d1)])
    # Extra implications of a single cutoff suffix per learner.
    r = min(l,u-ge_window)
    e2 = max(excess, s-t*l-b*r, root_bound(q-t*s-a*b*r,2*a-t))
    h2 = max(long_min,ceil_div(e2**2,q))
    if s > t*l+b*r:
        h2 = max(h2,ceil_div((s-t*l-b*r)**2, q-2*t*s+t*t*l))
    forced = long_after or 0
    ds_lo = max(d0,ceil_div(b*e2,a),m*forced)
    ds_hi = min(d1,b*(c-pre_blocks),(b*s+b*t*min(multi_hi,l))//a)
    hs_lo = max(int(ds_lo>0),h2,forced)
    hs_hi = min(ds_hi,l,multi_hi,c-pre_blocks)
    ps_lo = max(ds_lo,p0,s-capacity,l+multi_lo-u)
    suffix = dict(later=[ps_lo,p1],later_users=[max(hs_lo,l+multi_lo-u),min(h1,multi_hi)],
                  direct=[ds_lo,ds_hi],direct_users=[hs_lo,hs_hi])
    for result in (basic,general):
        for low, high in result.values():
            require(0 <= low <= high)
    # Unordered records need not admit a layout with one cutoff suffix.
    # An empty conditional bound rejects that extra assumption only.
    if any(lo>hi for lo,hi in basic_suffix.values()):
        basic_suffix=None
    if basic_suffix is None or any(lo>hi for lo,hi in suffix.values()):
        suffix=None
    else:
        for key in general:
            require(general[key][0] <= suffix[key][0] <= suffix[key][1] <= general[key][1])
    return dict(continuation_rows=c, multirow_users=[multi_lo,multi_hi],
                all_direct_noninitial=[entire_lo,b*c], excess_lower=excess,
                suffix_excess_lower=e2, basic=basic, basic_suffix=basic_suffix,
                general=general, suffix=suffix)


def omit(tree, opponents):
    """Compare fixed panels, retaining ties. No retuning or replacements."""
    require('cokt' in opponents and len(opponents)>1)
    require(all(type(v) in (int,float) and 0 <= v <= 100
                for v in [tree]+list(opponents.values())))
    def best(d):
        high=max(d.values())
        return sorted(k for k,v in d.items() if v == high), tree-high
    full, lead = best(opponents)
    reduced, new = best({k:v for k,v in opponents.items() if k!='cokt'})
    require(new >= lead)
    return dict(full=full, omitted=reduced, count=len(opponents), lead=lead,
                new_lead=new, change=new-lead, paired=tree-opponents['cokt'])


def _layouts(suffix):
    # Generate bit masks on reduced layouts. Values indicate eligibility
    # after the cutoff, never answers. The initial position is unscored.
    for lens in ((2,),(3,),(4,),(4,2),(4,3),(4,4),(4,4,2)):
        n=sum(lens)
        cases=(tuple([0]*i+[1]*(n-i)) for i in range(n+1)) if suffix else itertools.product((0,1),repeat=n)
        for flags in cases:
            before=n-sum(flags)
            post=direct=later=eligible=offset=0
            for j,size in enumerate(lens):
                for pos in range(1,size):
                    eligible+=1
                    if flags[offset+pos]:
                        post+=1
                        later+=int(j>0)
                        direct+=int(j>0 and pos<3)
                offset+=size
            yield len(lens), before, post, eligible-post, direct, later


def _verify(layout, suffix):
    r,b,s,pre,d,p = zip(*layout)
    if not sum(s):
        return
    u=len(layout)
    # Use only the extrema for one person and linear quartiles for two.
    quarts=[min(b)+j*(max(b)-min(b))/4 for j in range(5)]
    keys=dict(rows=sum(r),users=u,active=sum(x>0 for x in s),scored=sum(s),
              before=sum(pre),q=sum(x*x for x in s),
              ge_window=sum(x>=3 for x in b),quartiles=quarts,
              row=4,window=3,minimum=2)
    if suffix:
        keys.update(long_before=sum(x>=5 for x in b),
                    long_after=sum(x>1 and y<5 for x,y in zip(r,b)))
    res=bounds(**keys)
    if suffix:
        require(res['suffix'] is not None and res['basic_suffix'] is not None)
    for key,true in [('later',sum(p)),('direct',sum(d)),('later_users',sum(x>0 for x in p)),
                     ('direct_users',sum(x>0 for x in d))]:
        for tag in (('basic','basic_suffix','general','suffix') if suffix else ('basic','general')):
            low,high=res[tag][key]
            require(low<=true<=high)


def self_test():
    require(recover_q(5,25/13)==13)
    for i in range(300):
        v=root_bound(i,7)
        require(v*(v+7)>=i and (v==0 or (v-1)*(v+6)<i))
    for z in _layouts(False):
        _verify([z],False)
    unordered=bounds(rows=2,users=1,active=1,scored=5,before=1,q=25,
                     ge_window=1,quartiles=[3]*5,row=4,window=3,minimum=2)
    require(unordered['suffix'] is None and unordered['general'] is not None)
    pairs=list(_layouts(True))
    for x,y in itertools.combinations_with_replacement(pairs,2):
        _verify([x,y],True)
    require(omit(60,dict(cokt=61,other=59))['change']==2)
    require(omit(60,dict(cokt=59,other=61))['change']==0)
    require(omit(60,dict(cokt=61,other=61))['full']==['cokt','other'])
    for fn in (lambda: omit(60,dict(cokt=59)),lambda: recover_q(7,3.5+0.1)):
        try:
            fn()
        except ValueError:
            continue
        raise ValueError("invalid input accepted")
    return dict(self_test="pass",scope="generated layouts and panel arithmetic only")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--self-test',action='store_true')
    choice.add_argument('--aggregate',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        answer=self_test()
    else:
        request=json.load(sys.stdin)
        require(isinstance(request,dict) and request and set(request)<={'counts','panel'})
        answer={}
        if 'counts' in request:
            answer['bounds']=bounds(**request['counts'])
        if 'panel' in request:
            answer['omission']=omit(**request['panel'])
    print(json.dumps(answer,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
