"""PR45 Step 3B: seal all fitting-local predictors before reporting full coverage."""
import argparse
from collections import Counter
import hashlib
import json
import warnings
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from feature_research import arbiter_predictors as pred, arbiter_registration as reg
from feature_research import final_upstream_inputs, research_records as records, stage4_nested as n

REGISTERED = 'c3_20261201_161036'
COMPARATORS = 'c4_20261125_220626'
NAME = 'predictive_seal'
CODE = (*n.CODE_FILES, 'feature_research/arbiter_predictive.py', 'feature_research/arbiter_predictors.py',
        'feature_research/arbiter_predictive_report.py', 'feature_research/arbiter_registration.py',
        'feature_research/final_upstream_inputs.py', 'feature_research/stage4_comparators.py',
        'feature_research/linear_arbiter.py', 'shared/stage1/oof_calibration.py')


def require(test, context):
    if not test:
        raise ValueError(context)


def fit_caps(p):
    return dict(formula=p['formula_fits'], trees=p['meta_tree_fits'],
                ridge=p['linear_ridge_cap'], maps=p['sigmoid_cap'])


def disposition(name, lock):
    if 'unavailable' in lock or 'inner_key' not in lock:
        return 'unavailable'
    if lock.get('incomplete'):
        return 'inconclusive'
    if name in ('meta_fixed','meta_logloss'):
        return 'diagnostic only'
    return 'eligible'


class Budget:
    def __init__(self, spec, start, journal):
        p = spec['per_partition']
        self.caps = fit_caps(p)
        self.start = perf_counter()
        self.deadline = min(start+spec['seconds']['all_predictive'],
                            self.start+spec['seconds']['per_partition'])
        self.counts = Counter()
        self.events = []
        self.journal = journal

    def check(self):
        now = perf_counter()
        if now >= self.deadline:
            raise TimeoutError("Registered predictive deadline")
        return now-self.start

    def fit(self, kind, key, method, *args, **kwargs):
        self.check()
        if self.counts[kind] >= self.caps[kind]:
            raise TimeoutError(f"Registered {kind} cap")
        self.counts[kind] += 1
        event = dict(kind=kind, key=key, status='started')
        self.events.append(event)
        self.journal(event)
        t0 = perf_counter()
        try:
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter('always')
                try:
                    result = method(*args, **kwargs)
                finally:
                    event['warnings'] = [f'{w.category.__name__}: {w.message}' for w in emitted]
            for warning in emitted:
                warnings.showwarning(warning.message,warning.category,warning.filename,warning.lineno)
            self.check()
        except BaseException as exc:
            event.update(status='failed or stopped', reason=str(exc))
            raise
        else:
            event['status'] = 'completed'
            return result
        finally:
            event['seconds'] = perf_counter()-t0
            self.journal(event)


def verified():
    receipt = reg.verify(REGISTERED)  # recursively authenticates original registration and all parents
    tables, live = final_upstream_inputs.verified_inputs()
    bound = receipt['boundary']
    prior = records.read_run_record(bound['run'], 'final_upstream_inputs', root=reg.ROOT)
    for key in ('roles','population','tables_sha256','frozen_inputs','feature_contracts','upstream_run'):
        require(live[key] == prior[key], 'Changed Step 2B '+key)
    require({u:n._digest(t) for u,t in tables.items()} == bound['tables_sha256'], 'Changed ordered inputs')
    require(receipt['content_sha256']=='a696699e23356959afc0ca55057a39a4a63ea79b3f4db7247839b27f04ba27cd',
            'Amended registration identity')
    return tables, receipt


def history(tables, receipt, outer, inner):
    parents = {}
    archives = {}
    index = tables['glass'].index
    for path in receipt['parents']:
        folder, run, name = path.split('/')
        if name not in ('nested_references','voter_diagnostics','linear_arbiter','stage4_comparators'):
            continue
        r = records.read_run_record(run,name,root=n.LOGS)
        require(r['content_sha256'] == receipt['parents'][path], 'Parent '+path)
        parents[name] = r
        if 'predictions' in r:
            require(r['predictions']['rows_sha256'] == n._array_digest(pd.util.hash_pandas_object(index).to_numpy()),
                    'Archive row identity')
            if (n.LOGS/run/r['predictions']['file']).exists():
                archives[name] = n.load_predictions(run,index=index,record_name=name)[1]
    ref = parents['nested_references']
    comparator = parents['stage4_comparators']
    require(ref['inputs']['tables_sha256'] == receipt['boundary']['tables_sha256'] and
            comparator['nested']['content_sha256'] == ref['content_sha256'], 'Historical input lineage')
    for path, digest in comparator['code']['files_sha256_lf'].items():
        if path.endswith('.py'):
            data = (records.BANK_ROOT/path).read_bytes().replace(b'\r\n',b'\n')
            require(hashlib.sha256(data).hexdigest()==digest, 'Replay implementation '+path)
    require(ref['design']['outer']['fingerprint'] == n.fold_fingerprint(outer), 'Outer split')
    for k, ids in inner.items():
        require(ref['design']['inner']['fingerprints'][str(k)] == n.fold_fingerprint(ids), 'Inner split')
    if 'nested_references' in archives:
        a = archives['nested_references']
        require(np.array_equal(a['outer_fold'],outer) and all(np.array_equal(a['inner_fold'][k,outer!=k],ids)
                and np.all(a['inner_fold'][k,outer==k]==-1) for k,ids in inner.items()), 'Archive folds')
    # The accepted comparator receipt replays the PR43 formula and corrected Linear implementations.
    # Bind each proposal, the route gate and threshold-free diagnostic to the same frozen splits.
    for key in ('voter_diagnostics','linear_arbiter','stage4_comparators'):
        require(all(ref['inputs'].get(k)==v for k,v in parents[key]['inputs'].items()), 'Parent split '+key)
    return parents, archives


def meta_choices(scores, y, ids):
    f2, objective = n.MetaXGB([]).select(scores,y,ids)
    losses = [float(log_loss(y,s.ranking.to_numpy(dtype=float),labels=[0,1])) for s in scores]
    ll = min(range(len(losses)),key=losses.__getitem__)
    return f2, ll, objective, losses


def controls(train, target, ids, outer, arm, k, hist, archives, budget, save, locks):
    proc = hist['nested_references']['procedures'][arm]
    configs = []
    for j in range(4):
        fit = train if j == 3 else train[ids!=j]
        evaluation = target if j == 3 else train[ids==j].drop(columns='y')
        model = (proc['glass_formula']['configuration'][k] if j == 3 else
                 budget.fit('formula', str(j), pred.comp.FORMULA.fit,n.FORMULA,fit))
        configs.append(model)
        for variant in (['formula','normalized'] if arm=='glass' else ['formula']):
            frame = pred.formula(model,evaluation,variant=='normalized')
            if j == 3:
                budget.check()
                save(variant+'.outer',frame)
                locks[variant] = dict(inner_key=variant+'.inner',probability=False,cut=None,
                                      configurations=configs,locked_seconds=budget.check(),outer_source='PR43 nested formula')
            else:
                save(variant+'.inner',frame,ids==j)
    params = proc['meta_xgb']['candidates']
    fixed, = proc['meta_xgb_accepted_params']['candidates']
    estimator = n.MetaXGB(params)
    require(len(params)==12 and len({tuple(sorted(p.items())) for p in params})==12, 'Meta space')
    arrays = archives.get('nested_references',{})
    extra = archives.get('stage4_comparators',{})
    scores, failures = [], {}
    inner_cache, outer_cache = {}, {}
    sources = {}
    inner_errors = {}
    for i, config in enumerate([*params,fixed]):
        key = tuple(sorted(config.items()))
        tag = 'meta_xgb_accepted_params' if i==12 else 'meta_xgb'
        try:
            if key in inner_errors and not (arrays and i==12):
                raise ValueError(inner_errors[key])
            budget.check()
            if key not in inner_cache:
                if arrays:
                    raw = arrays[f'{arm}.{tag}.inner.ranking'][0 if i==12 else i,k,outer!=k]
                    require(np.isfinite(raw).all(),'Incomplete historical proposal')
                    sources[f'inner.{i}'] = 'PR43 nested'
                else:
                    raw = np.empty(len(train))
                    for j in range(3):
                        model = budget.fit('trees',f'{i}.{j}',estimator.fit,config,train[ids!=j])
                        raw[ids==j] = estimator.score(model,train[ids==j].drop(columns='y')).ranking
                    require(np.isfinite(raw).all(),'Nonfinite inner tree predictions')
                    save(f'meta_proposal{i}.inner',dict(ranking=raw))
                    sources[f'inner.{i}'] = 'new'
                inner_cache[key] = pd.DataFrame(dict(ranking=raw),index=train.index)
            scores.append(inner_cache[key])
        except (ValueError, RuntimeError, TimeoutError) as exc:
            inner_errors[key] = str(exc)
            failures[str(i)] = str(exc)
            scores.append(None)
    search_failed = any(str(i) in failures for i in range(12))
    choices = [('meta_fixed',12)]
    objective, losses = {}, []
    if search_failed:
        for name in ('meta','meta_logloss'):
            locks[name] = dict(unavailable='Incomplete twelve-proposal search', failures=failures)
    else:
        f2, ll, objective, losses = meta_choices(scores[:12],train.y.to_numpy(),ids)
        if arrays:
            require(f2==proc['meta_xgb']['selection'][k]['chosen'], 'Historical F2 replay differs')
        choices.extend([('meta',f2),('meta_logloss',ll)])
    old_winner = proc['meta_xgb']['selection'][k]['chosen']
    outer_errors = {}
    for name,i in choices:
        if scores[i] is None:
            locks[name] = dict(unavailable=failures[str(i)])
            continue
        config = fixed if i==12 else params[i]
        key = tuple(sorted(config.items()))
        if key in outer_errors:
            locks[name] = dict(unavailable=outer_errors[key])
            continue
        try:
            budget.check()
            if key not in outer_cache:
                tag = 'meta_xgb_accepted_params' if config==fixed else 'meta_xgb' if i==old_winner else None
                extra_key = f'{arm}.{k}.{i}.outer_raw'
                if tag and arrays:
                    out = arrays[f'{arm}.{tag}.outer.ranking'][outer==k]
                    source = 'PR43 nested '+tag
                elif extra_key in extra:
                    out = extra[extra_key]
                    source = 'PR43 comparator '+extra_key
                else:
                    model = budget.fit('trees',f'outer.{i}',estimator.fit,config,train)
                    out = estimator.score(model,target).ranking.to_numpy()
                    source = 'new'
                outer_cache[key] = out,source
            out, source = outer_cache[key]
            cut = pred.full_cut(train.y,scores[i].ranking)
            save(name+'.inner',pred.scalar(scores[i].ranking,cut))
            save(name+'.outer',pred.scalar(out,cut))
            budget.check()
            locks[name] = dict(inner_key=name+'.inner',candidate=i,params=config,cut=cut,probability=False,
                               locked_seconds=budget.check(),source=source,inner_sources=sources,objective=objective,losses=losses,failures=failures)
        except (ValueError, RuntimeError, TimeoutError) as exc:
            outer_errors[key] = str(exc)
            locks[name] = dict(unavailable=str(exc))




def planned_fits(parents, archives, inner):
    """Budget the common controls before launching fits, using accepted diagnostic winners."""
    plan = {}
    for arm in n.UPSTREAMS:
        proc = parents['nested_references']['procedures'][arm]
        params = proc['meta_xgb']['candidates']
        fixed, = proc['meta_xgb_accepted_params']['candidates']
        design = parents['stage4_comparators']['results'][arm]['design']
        for k in inner:
            meta = design[k]['meta']
            distinct = {tuple(sorted(p.items())) for p in [*params,fixed]}
            winners = {tuple(sorted(params[i].items())):i for i in [meta['f2_winner'],meta['logloss_winner']]}
            winners.setdefault(tuple(sorted(fixed.items())),12)
            warm = 'nested_references' in archives
            inner_new = 0 if warm else 3*len(distinct)
            outer_new = 0
            for key,i in winners.items():
                if warm and (dict(key)==fixed or i==meta['f2_winner']):
                    continue
                if f'{arm}.{k}.{i}.outer_raw' not in archives.get('stage4_comparators',{}):
                    outer_new += 1
            plan[f'{arm}.{k}'] = dict(formula=3, formula_outer_reused=1,
                trees_expected=inner_new+outer_new, trees_inner=inner_new, trees_outer=outer_new,
                ridge_before_reuse_or_expansion=25, maps_before_reuse_or_expansion=4)
    return plan

def execute():
    tables, receipt = verified()
    protocol = reg.protocol()
    outer, inner = n.nested_folds(tables)
    hist, archives = history(tables,receipt,outer,inner)
    run = records.start_run(commit=3,seeds=dict(inner=42,sub=43,bootstrap=4503),root=reg.ROOT,
                            notebook=n.NOTEBOOK,code_files=CODE)
    bounds = protocol['budget']
    records.write_run_record(run,'predictive_plan',dict(registration=receipt['content_sha256'],
        inputs=receipt['boundary'], budget=bounds, archives=list(archives),
        expected_per_partition=planned_fits(hist,archives,inner),
        reuse='PR43 outer formula, exact unit outer Linear coefficients, frozen route gate, matching raw Meta archives'))
    arrays = dict(row_id=tables['glass'].index.to_numpy(),outer_fold=outer,y=tables['glass'].y.to_numpy())
    if arrays['row_id'].dtype.kind=='O':
        arrays['row_id'] = arrays['row_id'].astype(str)
    folds = {}
    start = perf_counter()
    with (run.folder/'predictive_attempts.jsonl').open('x') as journal, threadpool_limits(limits=1):
        for arm,t in tables.items():
            for col in t.columns.drop('y'):
                a = t[col].to_numpy()
                arrays[f'{arm}.{col}'] = a.astype(str) if a.dtype.kind=='O' else a
            for k,ids in inner.items():
                prefix = f'{arm}.{k}'
                train, target = t[outer!=k], t[outer==k].drop(columns='y')
                arrays[f'inner_fold.{k}'] = ids
                arrays[f'inner_label.{k}'] = train.y.to_numpy()
                arrays[f'inner_row.{k}'] = arrays['row_id'][outer!=k]
                def save(key, values, mask=None):
                    for col,values_array in values.items():
                        label = f'{prefix}.{key}.{col}'
                        v = np.asarray(values_array)
                        if mask is None:
                            arrays[label] = v
                        else:
                            if label not in arrays:
                                arrays[label] = np.empty((len(ids),*v.shape[1:]),dtype=v.dtype)
                            arrays[label][mask] = v
                def audit(e):
                    journal.write(json.dumps(dict(partition=prefix,**e))+'\n')
                    journal.flush()
                budget = Budget(bounds,start,audit)
                locks = {}
                issues = []
                try:
                    budget.check()
                    controls(train,target,ids,outer,arm,k,hist,archives,budget,save,locks)
                except (TimeoutError,RuntimeError,ValueError) as exc:
                    issues.append('controls: '+str(exc))
                try:
                    budget.check()
                    gate, = [g for g in hist['voter_diagnostics']['route_coefficients']
                             if g['upstream']==arm and g['outer_fold']==k]
                    old = hist['linear_arbiter']['results'][arm]['selection'][k]['configurations']
                    locks['linear'] = pred.linear_partition(train,target,ids,budget,save,old,gate)
                    if 'inner_key' in locks['linear']:
                        locks['linear']['locked_seconds'] = budget.check()
                    budget.check()
                except (TimeoutError,RuntimeError,ValueError) as exc:
                    locks['linear'] = dict(unavailable=str(exc))
                    issues.append('Linear: '+str(exc))
                names = ['formula','meta','meta_logloss','meta_fixed','linear']
                if arm=='glass':
                    names.append('normalized')
                for name in names:
                    lock = locks.setdefault(name,dict(unavailable='; '.join(issues) or 'Incomplete procedure'))
                    lock['disposition'] = disposition(name,lock)
                folds[prefix] = dict(locks=locks,lock_sha256=records.content_digest(locks),
                                     issues=issues,attempts=budget.events,start_seconds=budget.start-start,
                                     counts=dict(budget.counts),seconds=perf_counter()-budget.start)
    # Replaying an outer formula configuration is exact only if its native streams match PR43.
    historical_arrays = hist['nested_references']['predictions']['arrays']
    for arm in tables:
        if all('inner_key' in folds[f'{arm}.{k}']['locks']['formula'] for k in inner):
            for col in ('ranking','confidence','decision'):
                old = historical_arrays[f'{arm}.glass_formula.outer.{col}']
                replay = np.empty(len(outer),dtype=old['dtype'])
                for k in inner:
                    values = arrays[f'{arm}.{k}.formula.outer.{col}']
                    require(np.array_equal(values,values.astype(replay.dtype)), 'Formula precision changed')
                    replay[outer==k] = values
                require(n._array_digest(replay)==old['sha256'], 'Historical formula replay '+arm+'.'+col)
    index = tables['glass'].index
    # Shared folds, fixed diagnostics and normalization often give byte-identical arrays.
    aliases, by_digest = {}, {}
    for key in list(arrays):
        digest = n._array_digest(arrays[key])
        if digest in by_digest:
            aliases[key] = by_digest[digest]
            del arrays[key]
        else:
            by_digest[digest] = key
    manifest = dict(file=n.PREDICTIONS,rows_sha256=n._array_digest(pd.util.hash_pandas_object(index).to_numpy()),
                    arrays={k:dict(sha256=n._array_digest(v),dtype=v.dtype.str,shape=list(v.shape))
                            for k,v in arrays.items()})
    totals = Counter()
    completed = Counter()
    for part in folds.values():
        totals.update(part['counts'])
        completed.update(e['kind'] for e in part['attempts'] if e['status']=='completed')
    seal = dict(accounting=dict(attempted=dict(totals), completed=dict(completed),
                                failed_or_stopped=dict(totals-completed), upstream_fits=0, transfer_fits=0),
                plan_sha256=records.read_run_record(run.run_id,'predictive_plan',root=reg.ROOT)['content_sha256'],
                protocol_sha256=reg.DIGEST, registration=receipt['content_sha256'],inputs=receipt['boundary'],
                parent_receipts=receipt['parents'], aliases=aliases, folds=folds, predictions=manifest,
                seconds=perf_counter()-start, claim='Conditional on the upstream OOF producers.')
    n.write_predictions(run,NAME,seal,arrays,root=reg.ROOT)
    from feature_research.arbiter_predictive_report import report
    result = report(run.run_id)
    print(records.write_run_record(run,'full_coverage',result),flush=True)
    return run.run_id


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verify', metavar='RUN_ID')
    args = cli.parse_args()
    if args.verify:
        from feature_research.arbiter_predictive_report import report
        actual = report(args.verify)
        stored = records.read_run_record(args.verify,'full_coverage',root=reg.ROOT)
        require(records.content_digest(actual)==stored['content_sha256'],'Full-coverage replay mismatch')
        print(args.verify,stored['content_sha256'])
        missing = [k for k,v in actual['metrics'].items() if 'unavailable' in v or v.get('incomplete_selection')]
        if missing:
            print('Inconclusive predictive evidence:', ', '.join(missing))
    else:
        print(execute())
