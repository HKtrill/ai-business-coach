"""PR45 Commit 4. Lock operating policies on inner OOF streams, then evaluate once."""
import argparse
from fractions import Fraction
from math import ceil
from time import perf_counter

import numpy as np

from feature_research import arbiter_predictive_report as predictive, arbiter_registration as reg
from feature_research import research_records as records, stage4_nested as n, stage4_policy as policy
from stage1_calibration.evidence import stratified_row_weights

RUN = 'c3_20261202_013515'
SEAL = '70bf7eaba7677188bac944c7b1fb2fd340d0561b9cacdca00de0bb293510d7f3'
FULL = '2e01c66dff648e253b4e144b3b34015f6736cc0c47941a0db226df798c54280a'
COST = dict(fp=1,fn=2,defer=.25)
require = predictive.runner.require


def parents():
    registration = reg.verify(predictive.runner.REGISTERED)
    seal = records.read_run_record(RUN,'predictive_seal',root=reg.ROOT)
    full = records.read_run_record(RUN,'full_coverage',root=reg.ROOT)
    require(seal['content_sha256']==SEAL and full['content_sha256']==FULL and full['seal']==SEAL and
            seal['registration']==registration['content_sha256'], 'Changed Commit 3 parent')
    predictive.authenticate(seal)
    return full


def ratio(a,b):
    return float(a/b) if b else None


def summary(y,d,keep):
    tp,fp,fn,tn = [int(np.count_nonzero(keep & (d==v) & (y==z)))
                   for v,z in [(1,1),(1,0),(0,1),(0,0)]]
    pos, neg = int(np.sum(y)), int(len(y)-np.sum(y))
    kept, deferred = tp+fp+fn+tn, len(y)-tp-fp-fn-tn
    correct = int(np.count_nonzero((~keep)&(d==y)))
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,rows=len(y),kept=kept,coverage=kept/len(y),
                positive_kept=tp+fn,negative_kept=fp+tn,positive_retention=ratio(tp+fn,pos),
                negative_retention=ratio(fp+tn,neg),retained_prevalence=ratio(tp+fn,kept),
                effective_recall=ratio(tp,pos),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                f1=ratio(2*tp,2*tp+fp+fn),f2=ratio(5*tp,5*tp+fp+4*fn),
                correct_deferred=correct,wrong_deferred=deferred-correct,
                loss=(fp+2*fn+.25*deferred)/len(y),
                sensitivity={str(c):(fp+2*fn+c*deferred)/len(y) for c in (.1,.5)})


def floors(row):
    return (row['coverage']>=.5 and min(row['positive_kept'],row['negative_kept'])>=20 and
            min(row['positive_retention'],row['negative_retention'])>=.5)


def actions(frame, lock):
    t = lock['class_cut']
    if t is None:
        d = frame['decision']
        c = (abs(frame['terms'].sum(axis=1)) if lock['confidence']=='absolute signed sum'
             else frame['confidence'])
    else:
        d = (frame['ranking']>=t).astype('i1')
        c = abs(frame['ranking']-t)
    return d,c,c>=lock['cut']


def select(frame,y,ids,t,spec,stage1=None,*,diagnostic=False):
    groups = [np.ones(len(y),bool),*(ids==j for j in range(3))]
    require(set(np.unique(ids))=={0,1,2} and len(ids)==len(y),'Missing inner partition')
    calibration = {}
    if stage1 is not None:
        p = frame['ranking']
        require(np.isfinite(p).all() and np.all((p>=0)&(p<=1)), 'Invalid probability stream')
        for j,g in enumerate(groups):
            brier = float(np.mean((p[g]-y[g])**2))
            baseline = float(np.mean((stage1[g]-y[g])**2))
            ece = float(n.calculate_ece(y[g],p[g]))
            calibration[str(j)] = dict(brier=brier,stage1_brier=baseline,ece=ece,
                                       passed=brier<=baseline+.005 and ece<=.05)
    origin = dict(class_cut=t,confidence='winning vote' if t is None else 'class-cut distance',cut=0.)
    original,_,all_rows = actions(frame,origin)
    recalls = [summary(y[g],original[g],all_rows[g])['effective_recall'] for g in groups]

    def grid(setting, prescriptions):
        d,c,_ = actions(frame,setting)
        require(np.isfinite(c).all() and min(c)>=0,'Invalid confidence')
        ordered = np.sort(c)[::-1]
        rows = []
        for g in prescriptions:
            rank = ceil(Fraction(str(g))*len(c))
            cut = 0. if g==1 else float(ordered[rank-1])
            keep = c>=cut
            evidence = [summary(y[m],d[m],keep[m]) for m in groups]
            ok = all(r['passed'] for r in calibration.values()) and all(floors(v) and v['effective_recall']>=r-.02 for v,r in zip(evidence,recalls))
            rows.append(dict(**{**setting,'cut':cut}, prescription=g,eligible=ok and g>=.5,
                             pooled=evidence[0],folds=evidence[1:]))
        return rows

    def best(rows):
        eligible = [r for r in rows if r['eligible']]
        return min(eligible,key=lambda r:(r['pooled']['loss'],-r['pooled']['coverage'],r['cut']))
    base = grid(origin,spec['prescribed_coverage'])
    full = base[-1]
    chosen, expanded = None,[]
    if full['eligible'] and not diagnostic:
        chosen = best(base)
        if chosen is full or full['pooled']['loss']-chosen['pooled']['loss'] < .005-1e-12:
            chosen = full
            alternatives = ([dict(origin,confidence='absolute signed sum')] if t is None else
                            [dict(origin,class_cut=q) for q in spec['thresholds'] if q!=t])
            for alt in alternatives:
                expanded.extend(grid(alt,[g for g in spec['prescribed_coverage'] if g>=.5]))
            if any(r['eligible'] for r in expanded):
                winner = best(expanded)
                if full['pooled']['loss']-winner['pooled']['loss']>=.005-1e-12:
                    chosen = winner
    compact = lambda row:{key:row[key] for key in ('class_cut','confidence','cut','prescription')}
    return dict(base=base,expanded=expanded,calibration=calibration,selected=None if chosen is None else compact(chosen))


def lock_all(protocol,timings=None):
    begin = perf_counter()
    locks = {}
    for arm in n.UPSTREAMS:
        for k in range(5):
            start = perf_counter()
            specs,local = predictive.fitting_local(RUN,arm,k,include_policy_inputs=True)
            part = {}
            for name,lock in specs.items():
                if 'inner_key' not in lock:
                    part[name] = dict(disposition=lock['disposition'])
                    continue
                prefix = f"{arm}.{k}.{lock['inner_key']}."
                frame = {key[len(prefix):]:v for key,v in local.items() if key.startswith(prefix)}
                part[name] = select(frame,local[f'inner_label.{k}'],local[f'inner_fold.{k}'],lock['cut'],protocol['policy'],
                                    local['stage1_proba'] if lock['probability'] else None,
                                    diagnostic=lock['disposition']!='eligible')
                part[name]['disposition'] = lock['disposition']
                part[name]['row_ids_sha256'] = n._array_digest(local[f'inner_row.{k}'])
                if (perf_counter()-start>protocol['budget']['seconds']['policy_per_partition'] or
                        perf_counter()-begin>protocol['budget']['seconds']['policy_total']):
                    raise TimeoutError('Policy selection exceeded registered budget')
            locks[f'{arm}.{k}'] = part
            if timings is not None:
                timings[f'{arm}.{k}'] = perf_counter()-start
    return dict(parent=SEAL,protocol=reg.DIGEST,partitions=locks,predictive_fits=0)


def evaluate(locks,full,protocol):
    _,a = predictive.load(RUN)
    y,fold = a['y'],a['outer_fold']
    grid = protocol['policy']['prescribed_coverage']
    curves, base_curves, output, streams = {},{},{},{}
    for arm in n.UPSTREAMS:
        names = locks['partitions'][f'{arm}.0']
        for name in names:
            key = arm+'.'+name
            parts = [locks['partitions'][f'{arm}.{k}'][name] for k in range(5)]
            supported = all(p.get('selected') is not None for p in parts)
            result = output[key] = {}
            labels = list(map(str,grid))
            if supported:
                labels.append('selected')
            else:
                result['unavailable'] = 'Diagnostic, incomplete, or unsupported full policy'
            available = [k for k,part in enumerate(parts) if 'base' in part]
            for label in labels:
                d = np.empty(len(y),dtype='i1')
                keep = np.empty(len(y),bool)
                rows,areas,attribution = [],[],[]
                for k in available:
                    part = parts[k]
                    at = fold==k
                    prefix = f'{arm}.{k}.{name}.outer.'
                    frame = {col:a[prefix+col] for col in ('decision','ranking','confidence','terms') if prefix+col in a}
                    lock = part['selected'] if label=='selected' else next(r for r in part['base'] if str(r['prescription'])==label)
                    d[at],c,keep[at] = actions(frame,lock)
                    rows.append(summary(y[at],d[at],keep[at]))
                    if label=='1.0':
                        curve = policy.risk_curve(y[at],d[at],c,COST)
                        base_curves.setdefault(k,{})[key] = curve
                        areas.append(policy.partial_aurc(curve,.5))
                    if label=='selected':
                        base = next(r for r in part['base'] if r['prescription']==lock['prescription'])
                        for stage,changed in [('base',base),('classification',{**base,'class_cut':lock['class_cut']}),
                                              ('confidence',{**lock,'cut':base['cut']}),('deferral',lock)]:
                            dd,_,kk = actions(frame,changed)
                            attribution.append(dict(fold=k,stage=stage,**summary(y[at],dd,kk)))
                        curve = policy.risk_curve(y[at],d[at],c,COST)
                        curves.setdefault(k,{})[key] = curve
                        areas.append(policy.partial_aurc(curve,.5))
                if len(available)<5:
                    if rows:
                        result[label] = dict(folds=dict(zip(map(str,available),rows)),pooled=None)
                    continue
                result[label] = dict(pooled=summary(y,d,keep),own_recall_safeguard=summary(y,d,keep)['effective_recall']>=full['metrics'][key]['pooled']['recall']-.02,
                                     outer_absolute_support=all(floors(row) for row in rows),all_before_deferral=summary(y,d,np.ones(len(y),bool)),
                                     folds=rows,fold_all_before_deferral=[summary(y[fold==j],d[fold==j],np.ones(int(sum(fold==j)),bool)) for j in range(5)],
                                     fold_sd={m:float(np.std([r[m] for r in rows],ddof=1))
                                     for m in ('coverage','loss','effective_recall')},
                                     decision_sha256=n._array_digest(d),issued_sha256=n._array_digest(keep))
                if areas:
                    result[label].update(aurc=float(np.average(areas,weights=np.bincount(fold))),
                                         fold_aurc=areas,attribution=attribution)
                if label=='selected':
                    streams[key] = np.where(keep,np.where(d>y,1.,np.where(d<y,2.,0.)),.25)
    matched = {str(k):{str(g):policy.matched_risks(c,g) for g in grid} for k,c in curves.items()}
    primary = {('glass.normalized','glass.formula'),('glass.linear','glass.formula'),('blackbox.linear','blackbox.meta')}
    direct = ('glass.normalized','glass.linear')
    comparisons = {}
    deltas = {}
    for label,ap in full['paired_ap'].items():
        keys = label.split(' / ')
        if any(k not in streams for k in keys) or 'interval' not in ap:
            comparisons[label] = dict(nontransfer='inconclusive')
            continue
        deltas[label] = sum((-1)**(i+1)*streams[k] for i,k in enumerate(keys))
    unc = protocol['endpoints']['uncertainty']
    samples = {label:[] for label in deltas}
    start = perf_counter()
    for w in stratified_row_weights(y,fold,unc['replicates'],unc['seed']):
        if perf_counter()-start>protocol['budget']['seconds']['paired_reporting']:
            raise TimeoutError('Paired reporting budget exceeded')
        for label,v in deltas.items():
            samples[label].append(float(np.mean(w*v)))
    for label,delta in deltas.items():
        keys = tuple(label.split(' / '))
        ap = full['paired_ap'][label]
        alpha = .05/6 if keys in primary or keys==direct else .05
        ci = np.quantile(samples[label],[alpha/2,1-alpha/2]).tolist()
        byfold = [float(delta[fold==k].mean()) for k in range(5)]
        loss = dict(benefit=float(delta.mean()),interval=ci,folds=byfold,sd=float(np.std(byfold,ddof=1)))
        c = comparisons[label] = dict(ap=ap,loss=loss,role=ap['role'])
        if keys in primary:
            first,ref = (output[k]['selected'] for k in keys)
            v,r = first['pooled'],ref['pooled']
            checks = dict(outer_support=all(floors(row) for row in first['folds']),
                retention=all(v[m]>=r[m]-.02 for m in ('positive_retention','negative_retention','effective_recall')),
                own_recall=v['effective_recall']>=output[keys[0]]['1.0']['pooled']['effective_recall']-.02,
                partial_aurc=first['aurc']<=ref['aurc']+.005)
            prediction = full['metrics'][keys[0]]
            for j,(valid,q) in enumerate(zip(prediction['probability_by_fold'],prediction['folds'])):
                if valid:
                    checks[f'probability_fold_{j}'] = q['ece']<=.05 and q['brier']<=q['stage1_brier']+.005
            if 'brier' in prediction['pooled']:
                q = prediction['pooled']
                checks['probability_pooled'] = q['ece']<=.05 and q['brier']<=q['stage1_brier']+.005
            c.update(safeguards=checks,nontransfer=reg.disposition(
                [(*v['interval'],v['benefit'],v['sd'],.005) for v in (ap,loss)],all(checks.values()),True))
    base_matched = {str(k):{str(g):policy.matched_risks(c,g) for g in grid} for k,c in base_curves.items()}
    return dict(parent=SEAL,full_coverage_parent=FULL,policies=output,matched=matched,
                base_matched=base_matched,comparisons=comparisons,
                claim='Conditional on the upstream OOF producers.',pseudo_random_seed=unc['seed'])


def locked_curve(run_id, arm, name, k):
    """Reproduce every attainable confidence tie group on a locked outer partition."""
    saved = records.read_run_record(run_id,'operating_locks',root=reg.ROOT)
    require(saved['parent']==SEAL and saved['protocol']==reg.DIGEST,'Curve provenance')
    _,a = predictive.load(RUN)
    tag = f'{arm}.{k}.{name}.outer.'
    frame = {key[len(tag):]:v for key,v in a.items() if key.startswith(tag)}
    d,c,_ = actions(frame,saved['partitions'][f'{arm}.{k}'][name]['selected'])
    return policy.risk_curve(a['y'][a['outer_fold']==k],d,c,COST)


def run_policy(verify=None):
    from feature_research import arbiter_transfer as transfer
    protocol = reg.protocol()
    full = parents()
    timings = {}
    built = lock_all(protocol,timings)
    def checkpoint(name,body):
        if not verify:
            records.write_run_record(run,name,body)
        saved = records.read_run_record(run_id,name,root=reg.ROOT)
        require(saved['content_sha256']==records.content_digest(body),name+' replay mismatch')
        return saved['content_sha256']
    if verify:
        run_id = verify
    else:
        run = records.start_run(commit=4,seeds=dict(paired=4503,transfer=4504),notebook=n.NOTEBOOK,
            root=reg.ROOT,code_files=(*predictive.runner.CODE,'feature_research/arbiter_operating.py',
            'feature_research/arbiter_transfer.py','feature_research/stage4_holdout.py','feature_research/voter_diagnostics.py'))
        run_id = run.run_id
    if not verify:
        records.write_run_record(run,'operating_runtime',dict(partition_seconds=timings,
                                 total_seconds=sum(timings.values()),predictive_fits=0))
    runtime = records.read_run_record(run_id,'operating_runtime',root=reg.ROOT)
    limits = protocol['budget']['seconds']
    require(set(runtime['partition_seconds'])==set(built['partitions']) and
            all(0<=v<=limits['policy_per_partition'] for v in runtime['partition_seconds'].values()) and
            runtime['total_seconds']<=limits['policy_total'] and runtime['predictive_fits']==0,'Policy budget')
    built['runtime_sha256'] = runtime['content_sha256']
    locked = checkpoint('operating_locks',built)
    # First access to outer outcomes in this run follows the write-once ten-partition lock.
    report = evaluate(built,full,protocol)
    report['lock_sha256'] = locked
    evidence = checkpoint('operating_evaluation',report)
    history,compatibility = transfer.inventory()
    ordering = transfer.allocation(report)
    allocation = checkpoint('transfer_allocation',dict(evaluation=evidence,order=ordering,history=compatibility,
        native_transfer='Historical v1 summaries alone leave the native freeze unresolved. Replay native GLASS if the allocated formula pool supplies its missing replicas.',
        fallback='Only independently cleared alternatives remain available after the first-ranked check.'))
    result = transfer.sensitivity(run_id if verify else run,ordering,history,protocol,built,prior=verify)
    digest = checkpoint('operating_handoff',dict(allocation=allocation,transfer=result,predictive_fits=0,
                            upstream_fits=0,final_selection='Reserved for Commit 5'))
    print(run_id,digest)
    return run_id


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',metavar='RUN_ID')
    run_policy(parser.parse_args().verify)
