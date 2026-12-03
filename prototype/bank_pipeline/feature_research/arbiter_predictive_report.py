"""Fit-free replay of the PR45 full-coverage endpoints after predictive sealing."""
from time import perf_counter
from collections import Counter
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from feature_research import arbiter_predictive as runner, upstream_baselines
from stage1_calibration.evidence import stratified_row_weights

n, reg = runner.n, runner.reg


def metrics(y, p, d, valid):
    tp, fp = int(sum((d==1)&(y==1))), int(sum((d==1)&(y==0)))
    fn, tn = int(sum((d==0)&(y==1))), int(sum((d==0)&(y==0)))
    result = dict(tp=tp,fp=fp,tn=tn,fn=fn,precision=tp/(tp+fp) if tp+fp else None,
                  recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn),f2=5*tp/(5*tp+fp+4*fn),
                  ap=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                  loss=(fp+2*fn)/len(y))
    if valid:
        result.update(brier=float(brier_score_loss(y,p)), logloss=float(log_loss(y,p,labels=[0,1])),
                      ece=float(n.calculate_ece(y,p)), boundaries=int(sum((p==0)|(p==1))))
    return result


def bootstrap_ap(y, p):
    order = np.argsort(-p,kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(p[order])),len(p)-1]
    positive = y[order]
    def ap(w):
        weight = w[order]
        tp = np.cumsum(weight*positive)[ends]
        total = np.cumsum(weight)[ends]
        precision = np.divide(tp,total,out=np.zeros(len(tp)),where=total>0)
        return float(np.sum(precision*np.diff(tp,prepend=0))/tp[-1])
    return ap


def verify_accounting(record, plan):
    bounds = reg.protocol()['budget']
    runner.require(plan['budget']==bounds, 'Registered fit budget')
    caps = runner.fit_caps(bounds['per_partition'])
    runner.require(set(record['folds'])=={f'{arm}.{k}' for arm in n.UPSTREAMS for k in range(5)},
                   'Missing predictive partition')
    totals, completed = Counter(), Counter()
    journal = reg.ROOT / record['run']['run_id'] / 'predictive_attempts.jsonl'
    with journal.open() as stream:
        for prefix, part in sorted(record['folds'].items(), key=lambda item:item[1]['start_seconds']):
            runner.require(0<=part['start_seconds'] and part['start_seconds']+part['seconds']<=record['seconds'],
                           'Partition elapsed time')
            counts = Counter()
            for event in part['attempts']:
                kind = event['kind']
                runner.require(kind in caps and event['status'] in ('completed','failed or stopped')
                               and 0 <= event['seconds'] <= part['seconds'], 'Invalid fit event')
                identity = dict(kind=kind,key=event['key'],partition=prefix)
                runner.require(json.loads(stream.readline())==dict(identity,status='started') and
                               json.loads(stream.readline())==dict(partition=prefix,**event), 'Fit journal mismatch')
                counts[kind] += 1
                if event['status']=='completed':
                    completed[kind] += 1
            runner.require(dict(counts)==part['counts'] and all(counts[k]<=caps[k] for k in caps),
                           'Partition fit accounting '+prefix)
            totals.update(counts)
            for name,lock in part['locks'].items():
                runner.require(lock['disposition']==runner.disposition(name,lock),'Candidate disposition')
                if 'inner_key' in lock:
                    t = lock['locked_seconds']
                    runner.require(0<=t<=min(part['seconds'],bounds['seconds']['per_partition']) and
                                   t+part['start_seconds']<=bounds['seconds']['all_predictive'],
                                   'Predictive lock outside deadline')
        runner.require(not stream.read().strip(),'Unreconciled fit journal entries')
    runner.require(record['accounting']==dict(attempted=dict(totals),completed=dict(completed),
                   failed_or_stopped=dict(totals-completed),upstream_fits=0,transfer_fits=0),'Total fit accounting')


def replay_parents(record, arm, k, outside, warm):
    def parent(name):
        path, = [key for key in record['parent_receipts'] if key.endswith('/'+name)]
        _, identity, _ = path.split('/')
        rec = runner.records.read_run_record(identity,name,root=n.LOGS)
        runner.require(rec['content_sha256']==record['parent_receipts'][path],'Changed selection parent')
        return rec
    nested = parent('nested_references')
    gate, = [g for g in parent('voter_diagnostics')['route_coefficients']
             if g['upstream']==arm and g['outer_fold']==k]
    raw = None
    if warm:
        manifest = nested['predictions']
        key = arm+'.meta_xgb.inner.ranking'
        with np.load(n.LOGS/nested['run']['run_id']/manifest['file'],allow_pickle=False) as z:
            value = z[key]
            runner.require(n._array_digest(value)==manifest['arrays'][key]['sha256'],'Historical inner scores')
            raw = list(value[:,k,~outside])
            fixed_key = arm+'.meta_xgb_accepted_params.inner.ranking'
            fixed = z[fixed_key]
            runner.require(n._array_digest(fixed)==manifest['arrays'][fixed_key]['sha256'],'Historical fixed scores')
            raw.append(fixed[0,k,~outside])
    return nested['procedures'][arm], gate['status'], raw


def verify_selection(record, arm, k, read):
    prefix = f'{arm}.{k}.'
    locks = record['folds'][prefix[:-1]]['locks']
    y, ids = read(f'inner_label.{k}'), read(f'inner_fold.{k}')
    outside = read('outer_fold')==k
    warm = any('PR43 nested' in lock.get('inner_sources',{}).values() for lock in locks.values())
    proc, gate, old_scores = replay_parents(record,arm,k,outside,warm)
    params = proc['meta_xgb']['candidates']
    fixed, = proc['meta_xgb_accepted_params']['candidates']
    events = record['folds'][prefix[:-1]]['attempts']
    done = {(e['kind'],e['key']) for e in events if e['status']=='completed'}
    if 'inner_key' in locks['formula']:
        runner.require(all(('formula',str(j)) in done for j in range(3)), 'Formula fit accounting')
    for lock in locks.values():
        for source, origin in lock.get('inner_sources',{}).items():
            if origin=='new':
                i = source.split('.')[1]
                runner.require(all(('trees',f'{i}.{j}') in done for j in range(3)), 'Inner tree accounting')
        if lock.get('source')=='new':
            equivalent = [i for i,params_i in enumerate([*params,fixed]) if params_i==lock['params']]
            runner.require(any(('trees',f'outer.{i}') in done for i in equivalent),'Outer tree accounting')
    for key,fit in locks['linear'].get('fits',{}).items():
        if fit.get('source')=='new' or 'slope' in fit:
            runner.require(('maps' if 'slope' in fit else 'ridge',key) in done, 'Linear fit accounting')
    searched = [name for name in ('meta','meta_logloss') if 'inner_key' in locks[name]]
    if searched:
        scores = [pd.DataFrame(dict(ranking=old_scores[i] if warm else
                                   read(prefix+f'meta_proposal{i}.inner.ranking'))) for i in range(12)]
        f2,ll,objective,losses = runner.meta_choices(scores,y,ids)
        for name in searched:
            lock = locks[name]
            i = f2 if name=='meta' else ll
            runner.require(not any(str(i) in lock['failures'] for i in range(12)) and
                           (lock['candidate'],lock['params'],lock['objective'],lock['losses'])==
                           (i,params[i],objective,losses) and
                           np.array_equal(read(prefix+lock['inner_key']+'.ranking'),scores[i].ranking),
                           'Meta selection replay '+name)
    if 'inner_key' in locks['meta_fixed']:
        fixed_lock = locks['meta_fixed']
        i = params.index(fixed) if fixed in params and f'inner.{params.index(fixed)}' in fixed_lock['inner_sources'] else 12
        fixed_raw = old_scores[i] if warm else read(prefix+f'meta_proposal{i}.inner.ranking')
        runner.require(np.array_equal(fixed_raw,read(prefix+'meta_fixed.inner.ranking')),'Fixed Meta stream')
        runner.require(fixed_lock['candidate']==12 and fixed_lock['params']==fixed,'Fixed Meta configuration')
    lin = locks['linear']
    if 'trials' in lin:
        visited, stats = set(), {}
        def screen(spec):
            name = runner.pred.spec_name(spec)
            visited.add(name)
            trial = lin['trials'][name]
            if 'failure' not in trial:
                p = read(prefix+name+'.inner.ranking')
                z = read(prefix+name+'.inner.logit')
                if spec[2]:
                    z = z.copy()
                    for j in range(3):
                        mapper = lin['fits'][f'{name}.map{j}']
                        z[ids==j] = mapper['slope']*z[ids==j]+mapper['intercept']
                runner.require(np.array_equal(runner.pred.expit(z),p),'Linear inner mapping')
                stats[spec] = runner.pred.trial_stats(spec,y,p,ids)
                runner.require(stats[spec]==trial,'Linear trial replay '+name)
        route = read(arm+'.route')[~outside]
        support = all(np.count_nonzero((route==state)&(y==label))>=20
                      for state in runner.pred.linear.STATES for label in (0,1))
        selected, decision = runner.pred.select_linear(screen,stats,gate,support)
        runner.require(visited==set(lin['trials']) and all(lin.get(key)==v for key,v in decision.items()),
                       'Linear selection replay')
        if 'inner_key' in lin:
            runner.require(lin['inner_key']==runner.pred.spec_name(selected)+'.inner' and
                           lin['probability']==bool(selected[2] or not selected[1]), 'Linear stream identity')
    for lock in locks.values():
        if 'inner_key' in lock and lock['cut'] is not None:
            p = read(prefix+lock['inner_key']+'.ranking')
            runner.require(runner.pred.full_cut(y,p)==lock['cut'],'Inner cut replay')


def authenticate(record):
    receipt = reg.verify(runner.REGISTERED)
    runner.require(all(runner.records.content_digest(f['locks'])==f['lock_sha256'] for f in record['folds'].values()),
                   'Changed predictive locks')
    plan = runner.records.read_run_record(record['run']['run_id'],'predictive_plan',root=reg.ROOT)
    verify_accounting(record,plan)
    runner.require(record['plan_sha256']==plan['content_sha256'] and plan['registration']==receipt['content_sha256'],
                   'Pre-fit plan identity')
    runner.require(record['registration']==receipt['content_sha256'] and record['protocol_sha256']==reg.DIGEST
                   and record['inputs']==receipt['boundary'] and record['parent_receipts']==receipt['parents'],
                   'Predictive seal provenance')


def fitting_local(run_id, arm, k, *, include_policy_inputs=False):
    """Expose just this fitting pool to Commit 4; never open its held-out outcomes."""
    record = runner.records.read_run_record(run_id,runner.NAME,root=reg.ROOT)
    authenticate(record)
    manifest = record['predictions']
    locks = record['folds'][f'{arm}.{k}']['locks']
    wanted = {f'inner_{name}.{k}' for name in ('row','label','fold')}
    prefixes = tuple(f"{arm}.{k}.{lock['inner_key']}."
                     for lock in locks.values() if 'inner_key' in lock
                     and (include_policy_inputs or lock['disposition']=='eligible'))
    wanted.update(key for key in (*manifest['arrays'],*record['aliases']) if key.startswith(prefixes))
    result = {}
    with np.load(reg.ROOT/run_id/manifest['file'],allow_pickle=False) as z:
        def read(key):
            location = record['aliases'].get(key,key)
            value = z[location]
            runner.require(n._array_digest(value)==manifest['arrays'][location]['sha256'],'Inner score '+key)
            return value
        verify_selection(record,arm,k,read)
        result = {key:read(key) for key in wanted}
        if include_policy_inputs:
            result['stage1_proba'] = read(arm+'.stage1_proba')[read('outer_fold')!=k]
    return locks, result


def load(run_id):
    record, arrays = n.load_predictions(run_id,root=reg.ROOT,record_name=runner.NAME)
    authenticate(record)
    arrays.update({key:arrays[source] for key,source in record['aliases'].items()})
    tables = {}
    for arm in n.UPSTREAMS:
        table = pd.DataFrame({col:arrays['y' if col=='y' else arm+'.'+col] for col in upstream_baselines.COLUMNS},
                             index=arrays['row_id'])
        runner.require(n._digest(table)==record['inputs']['tables_sha256'][arm],'Sealed upstream table '+arm)
        tables[arm] = table
    outer, inner = n.nested_folds(tables)
    runner.require(np.array_equal(outer,arrays['outer_fold']) and all(np.array_equal(ids,arrays[f'inner_fold.{k}'])
                   for k,ids in inner.items()),'Sealed fold identities')
    for k in inner:
        fit = outer!=k
        runner.require(np.array_equal(arrays[f'inner_label.{k}'],arrays['y'][fit]) and
                       np.array_equal(arrays[f'inner_row.{k}'],arrays['row_id'][fit]),'Inner alignment')
        for arm in n.UPSTREAMS:
            verify_selection(record,arm,k,arrays.__getitem__)
    return record, arrays


def report(run_id):
    sealed, a = load(run_id)
    protocol = reg.protocol()
    y, fold = a['y'], a['outer_fold']
    scores, results, votes = {}, {}, {}
    for arm in n.UPSTREAMS:
        arms = ['formula','meta','meta_logloss','meta_fixed','linear']
        if arm=='glass':
            arms.append('normalized')
        for name in arms:
            key = arm+'.'+name
            p,d = np.empty(len(y)),np.empty(len(y),dtype=int)
            parts, valid = [], []
            for k in range(5):
                at = fold==k
                prefix = f'{arm}.{k}'
                lock = sealed['folds'][prefix]['locks'].get(name,{})
                if 'inner_key' not in lock:
                    break
                tag = f'{prefix}.{name}.outer.'
                inner = f"{prefix}.{lock['inner_key']}."
                p[at], d[at] = a[tag+'ranking'],a[tag+'decision']
                if lock['cut'] is not None:
                    cut = runner.pred.full_cut(y[~at],a[inner+'ranking'])
                    runner.require(cut==lock['cut'] and np.array_equal(d[at],p[at]>=cut),'Predictive cut replay')
                if name=='linear':
                    z = a[tag+'logit']
                    mapper = lock['fits'].get('outer_map')
                    if mapper:
                        runner.require(mapper['logits_sha256']==n._array_digest(a[inner+'logit']) and
                                       mapper['labels_sha256']==n._array_digest(y[~at]),
                                       'Outer calibration population')
                        z = mapper['slope']*z+mapper['intercept']
                    runner.require(np.array_equal(p[at],runner.pred.expit(z)),'Outer calibration replay')
                if name=='normalized':
                    for scope in ('inner','outer'):
                        runner.require(np.array_equal(a[f'{prefix}.formula.{scope}.ranking'],
                                                      a[f'{prefix}.normalized.{scope}.ranking']),'Formula ranks changed')
                valid.append(lock['probability'])
                part = metrics(y[at],p[at],d[at],valid[-1])
                if valid[-1]:
                    part['stage1_brier'] = float(brier_score_loss(y[at],a[arm+'.stage1_proba'][at]))
                parts.append(part)
                if name=='formula':
                    conf = lock['configurations'][-1]
                    route = a[arm+'.route'][at]
                    actions = [a[arm+'.stage1_proba'][at]>=conf['lr'],a[arm+'.stage3_proba'][at]>=conf['ebm'],
                               route=='pass2']
                    pattern = np.where(route=='uncertain', 8, 4*(actions[2]==y[at])) + 2*(actions[1]==y[at]) + (actions[0]==y[at])
                    votes[prefix] = {str(i):int(sum(pattern==i)) for i in np.unique(pattern)}
            if len(parts)!=5:
                results[key] = dict(unavailable='Incomplete outer stream', folds_unavailable={str(j):
                    sealed['folds'][f'{arm}.{j}']['locks'][name].get('unavailable') for j in range(5)
                    if sealed['folds'][f'{arm}.{j}']['locks'][name]['disposition']=='unavailable'})
                continue
            results[key] = dict(folds=parts, pooled=metrics(y,p,d,all(valid)), probability_by_fold=valid)
            if all(valid):
                results[key]['pooled']['stage1_brier'] = float(brier_score_loss(y,a[arm+'.stage1_proba']))
            if any(sealed['folds'][f'{arm}.{k}']['locks'][name].get('incomplete') for k in range(5)):
                results[key]['incomplete_selection'] = True
            scores[key] = p
    # Signed linear combinations of paired AP estimates, all sharing the same row draws.
    F,M,N,L,B,T,X = ('glass.formula','glass.meta','glass.normalized','glass.linear',
                      'blackbox.formula','blackbox.meta','blackbox.linear')
    contrasts = [(N,F),(L,F),(X,T),(M,F),(T,B),(F,B),(M,T),(N,M),(L,M),(N,L),(M,F,B,T)]
    spec = protocol['endpoints']['uncertainty']
    use = [keys for keys in contrasts if all(k in scores for k in keys)]
    draws = {k:[] for k in use}
    functions = {key:bootstrap_ap(y,scores[key]) for keys in use for key in keys}
    start = perf_counter()
    for w in stratified_row_weights(y,fold,spec['replicates'],spec['seed']):
        if perf_counter()-start >= protocol['budget']['seconds']['paired_reporting']:
            raise TimeoutError("Reporting cap reached; sealed scores preserved")
        values = {key:f(w) for key,f in functions.items() if key!=N or F not in functions}
        if N in functions and F in functions:
            values[N] = values[F]
        for keys in use:
            draws[keys].append(sum(values[k]*(-1)**i for i,k in enumerate(keys)))
    comparisons = {}
    for keys in contrasts:
        label = ' / '.join(keys)
        if any(results[k].get('incomplete_selection') for k in keys):
            comparisons[label] = dict(unavailable='Incomplete fitting-local decision evidence')
            continue
        if keys not in draws:
            comparisons[label] = dict(unavailable='Incomplete paired evidence')
            continue
        conservative = keys in contrasts[:3] or keys==(N,L)
        alpha = .05/6 if conservative else .05
        benefit = lambda parts: sum(parts(k)*(-1)**i for i,k in enumerate(keys))
        by_fold = [benefit(lambda k:results[k]['folds'][j]['ap']) for j in range(5)]
        comparisons[label] = dict(benefit=benefit(lambda k:results[k]['pooled']['ap']),folds=by_fold,
                                  sd=float(np.std(by_fold,ddof=1)),interval=np.quantile(draws[keys],
                                  [alpha/2,1-alpha/2]).tolist(),role='primary AP' if keys in contrasts[:3]
                                  else 'secondary selection aid' if keys==(N,L) else 'secondary descriptive')
    return dict(seal=sealed['content_sha256'],conditional_on='upstream OOF producers', metrics=results,
                paired_ap=comparisons,voter_correctness=votes,
                voter_pattern='1 stage1 correct, 2 stage3 correct, 4 router correct, 8 router abstained',
                status='Full coverage only. Operating policies, transfer and architecture disposition pending.')


def read_summary(run_id):
    """Authenticated notebook view of an existing predictive run."""
    seal, _ = load(run_id)
    saved = runner.records.read_run_record(run_id,'full_coverage',root=reg.ROOT)
    runner.require(saved['seal']==seal['content_sha256'],'Report refers to another seal')
    return (pd.DataFrame({k:v.get('pooled',{}) for k,v in saved['metrics'].items()}).T,
            pd.DataFrame(saved['paired_ap']).T)
