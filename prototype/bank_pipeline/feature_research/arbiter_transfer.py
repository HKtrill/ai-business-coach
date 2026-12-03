"""Conditional PR45 transfer sensitivity on the PR43 simulated fitting/holdout split."""
from collections import Counter
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from feature_research import arbiter_operating as op, arbiter_predictors as pred, stage4_holdout as hold
from feature_research import voter_diagnostics as diag

n, require = op.n, op.require
HISTORY = dict(glass='c5_20261126_184203',blackbox='c5_20261126_104038')


def allocation(evaluation):
    comps = evaluation['comparisons']
    order = {}
    for arm,native,names in [('glass','formula',['normalized','linear']),('blackbox','meta',['linear'])]:
        qualified = [p for p in names if comps[f'{arm}.{p} / {arm}.{native}']['nontransfer']=='improved']
        if len(qualified)==2:
            direct = comps['glass.normalized / glass.linear']
            comparable = all(-.005<=direct[e]['interval'][0]<=direct[e]['interval'][1]<=.005
                             for e in ('ap','loss'))
            if not comparable:
                loss,ap = direct['loss']['benefit'],direct['ap']['benefit']
                if loss < -1e-12 or (abs(loss)<=1e-12 and ap < -1e-12):
                    qualified.reverse()
        order[arm] = qualified
    return order


def inventory():
    history = {arm:hold.verify(run,arm) for arm,run in HISTORY.items()}
    rules = op.records.read_run_record('c5_20261129_224417','router_rule_evidence',
                                        root=op.reg.ROOT.parent/'pr44')['evidence']
    require(not rules['transfer']['eligible'],'Changed PR44 first-issued evidence')
    return history,dict(stability=hold.a.verify(hold.FIVE),rules=rules['transfer'],
                        rule_identities=sorted({str(row['id']) for row in rules['rule_observations']}),
                        holdouts={arm:r['content_sha256'] for arm,r in history.items()},
                        compatibility='PR43 used v1 locks. Its Meta configuration was fixed. Its formula cells '
                        'used the full fitting-pool arbiter only. Neither record contains the complete PR45 '
                        'fold-replica and cut-transfer factorial. Linear was absent.')


def transfer_split():
    """Reconstruct PR43's stratified split without exposing held-out labels to the fitters."""
    seal = op.records.read_run_record(op.RUN,'predictive_seal',root=op.reg.ROOT)
    require(seal['content_sha256']==op.SEAL,'Transfer predictive parent')
    manifest = seal['predictions']
    with np.load(op.reg.ROOT/op.RUN/manifest['file'],allow_pickle=False) as archive:
        y,rows = archive['y'],archive['row_id']
    for key,value in [('y',y),('row_id',rows)]:
        require(n._array_digest(value)==manifest['arrays'][key]['sha256'],'Transfer split '+key)
    labels = pd.Series(y,index=rows)
    fitting,held = hold.split_rows(labels)
    return seal['folds'],labels.iloc[fitting],labels.index[held],lambda: y[held]


def frozen_frames(arm, historical, train_y, held_index):
    pool = SimpleNamespace(x=pd.DataFrame(index=train_y.index),h=pd.DataFrame(index=held_index),
                           y=train_y,folds={s:n.FoldPlan.build(train_y,k,42).fold_id
                                           for s,k in [('stage1',10),('router',5),('stage3',5)]})
    require(all(n._array_digest(v)==historical['folds'][s] for s,v in pool.folds.items()),'Holdout folds')
    for field,index in [('fit_ids',pool.x.index),('holdout_ids',pool.h.index)]:
        require(n._array_digest(pd.util.hash_pandas_object(index).to_numpy())==historical['split'][field],
                'Holdout row identities')
    def cached(stage,k,unused):
        original = historical.get('ilp_recovery') if stage=='stage1' else None
        binding = original['stage1_binding'] if original else historical['binding']
        arrays,info = hold.checkpoint(n.LOGS/'holdout_cache'/arm,binding,stage,k,None)
        entry, = [e for e in historical['ledger'][stage] if e['producer']==k]
        require(info['checkpoint']==entry['checkpoint'] and
                (not original or info['checkpoint']==original['receipts'][str(k)]),'Transfer cache receipt')
        return arrays,info
    train,hosts,_,_ = hold.assemble(pool,cached)
    return train,hosts


class TransferFitFailure(RuntimeError):
    """A numerical exception from the charged fitter, reproducible from its receipt."""


class TransferBudget:
    """Retain small fitted parameters so replay uses the same scoring and selection code."""
    def __init__(self, protocol, replay):
        self.started = perf_counter()
        self.seconds = protocol['budget']['seconds']['transfer_per_upstream']
        self.caps = op.predictive.runner.fit_caps(protocol['budget']['per_partition'])
        self.counts = Counter()
        self.entries = {}
        self.replay = replay
        self.stopped_at = None
        self.replay_stop = None

    def fit(self, kind, key, method, *args, **kwargs):
        tag = kind+'/'+key
        if tag in self.entries:
            raise AssertionError('Repeated transfer fit '+tag)
        replica = key.startswith('replica.')
        category = ('replica.' if replica else '')+kind
        cap = {'formula':5,'ridge':10,'maps':5}.get(kind,5) if replica else self.caps[kind]
        if self.counts[category]>=cap or tag==self.replay_stop or (self.replay is None and perf_counter()-self.started>=self.seconds):
            self.stopped_at = tag
            raise TimeoutError('Registered transfer limit')
        self.counts[category]+=1
        if self.replay is None:
            try:
                fit = method(*args,**kwargs)
            except (RuntimeError,ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
                self.entries[tag] = dict(failure=str(exc),error_type=type(exc).__name__)
                raise TransferFitFailure(str(exc)) from exc
            if kind=='ridge':
                value = [fit[0].tolist(),fit[1]]
            elif kind=='maps':
                value = [fit.a_,fit.b_]
            else:
                value = fit
        else:
            value = self.replay[tag]
            if isinstance(value,dict) and 'failure' in value:
                self.entries[tag] = value
                raise TransferFitFailure(value['failure'])
        self.entries[tag] = value
        if kind=='maps':
            mapper = pred.linear.PlattCalibrator()
            mapper.a_,mapper.b_ = value
            return mapper
        return (np.asarray(value[0]),value[1]) if kind=='ridge' else value


def combine(frames, formula):
    p = np.mean([f['ranking'] for f in frames],axis=0)
    if not formula:
        return dict(ranking=p)
    terms = np.mean([f['terms'] for f in frames],axis=0)
    pos,neg = np.maximum(terms,0).sum(axis=1),-np.minimum(terms,0).sum(axis=1)
    return dict(ranking=p,terms=terms,decision=(pos>neg).astype(int),confidence=np.maximum(pos,neg))


def prepare(name, train, historical, policy, expected, budget, gate):
    """All choices and numeric locks are functions of the simulated fitting rows."""
    y = train.y.to_numpy()
    ids = n.FoldPlan.build(y,3,42).fold_id
    formula = name in ('formula','normalized')
    normalized = name=='normalized'
    if formula:
        pieces = []
        for j in range(3):
            model = budget.fit('formula',str(j),pred.comp.FORMULA.fit,n.FORMULA,train[ids!=j])
            pieces.append(pred.formula(model,train[ids==j].drop(columns='y'),normalized))
        inner = {col:np.concatenate([p[col] for p in pieces])[np.argsort(np.concatenate(
            [np.flatnonzero(ids==j) for j in range(3)]))] for col in pieces[0]}
        full_model = historical['formula']
        def scorer(model,rows):
            return pred.formula(model,rows,normalized)
        cut = None
        def parity(frame,index,mode):
            values = pd.DataFrame({col:frame[col] for col in ('ranking','decision','confidence')},index=index)
            require(n._digest(values)==historical['locked_prediction_digests']['logit_margin' if normalized else 'glass_formula'][mode],
                    'Changed historical formula stream '+mode)
        parity(inner,train.index,'fitting_oof')
    else:
        streams = {}
        lock = pred.linear_partition(train,train.iloc[:1].drop(columns='y'),ids,budget,
                                     streams.__setitem__,{},gate)
        if lock.get('incomplete') or lock.get('selected')!=expected or 'inner_key' not in lock:
            return dict(status='inconclusive',reason='Fitting-pool selection unstable or incomplete',
                        selected=lock.get('selected')),None
        # The accepted PR45 Linear winner in all ten partitions was global/unit/identity at .01.
        require(expected==pred.spec_name(pred.BASE),'Unexpected accepted Linear specification')
        full_model = lock['fits'][str(('outer',.01,False,False))]
        def scorer(model,rows):
            z = pred.linear.logits(np.asarray(model['beta']),pred.linear.evidence(rows,model['thresholds']))
            return dict(ranking=expit(z))
        inner,cut = streams[lock['inner_key']],lock['cut']
    chosen = op.select(inner,y,ids,cut,policy,None if formula else train.stage1_proba.to_numpy())['selected']
    if chosen is None:
        return dict(status='inconclusive',reason='Unsupported fitting-pool lock'),None
    models = []
    local = []
    for j in range(5):
        at = train.stage3_fold.to_numpy()==j
        fit = train[~at]
        if formula:
            model = budget.fit('formula',f'replica.{j}',pred.comp.FORMULA.fit,n.FORMULA,fit)
        else:
            thresholds = pred.linear.cuts(fit)
            data = pred.linear.evidence(fit,thresholds)
            beta,_ = budget.fit('ridge',f'replica.{j}',pred.linear.ridge,*data,fit.y.to_numpy(),.01)
            model = dict(beta=beta.tolist(),thresholds=thresholds)
        models.append(model)
        validation = scorer(model,train[at].drop(columns='y'))
        local_cut = None if formula else pred.full_cut(y[at],validation['ranking'])
        local.append(op.select(validation,y[at],n.FoldPlan.build(y[at],3,42).fold_id,local_cut,policy,None if formula else train.stage1_proba.to_numpy()[at])['selected'])
    locks = dict(pool=chosen,full_class_cut=cut,local=local,predictive_spec=expected,
                 full_model=full_model,replica_models=models)
    if None in local:
        return dict(**locks,status='inconclusive',reason='Unsupported replica cut'),None

    def score(hosts):
        cells = {}
        for mode,rows in hosts.items():
            cells[mode+'.full'] = scorer(full_model,rows)
            if formula:
                parity(cells[mode+'.full'],rows.index,mode)
            cells[mode+'.average'] = combine([scorer(model,rows) for model in models],formula)
        return cells
    return locks,score


def match(arm, name, policies, lock, score):
    if score is None:
        return None
    fields = ('class_cut','confidence','prescription')
    definition = {key:lock['pool'][key] for key in fields}
    selected = [policies['partitions'][f'{arm}.{j}'][name].get('selected') for j in range(5)]
    folds = [j for j,v in enumerate(selected) if v and all(v[key]==definition[key] for key in fields)]
    lock['scope'] = dict(upstream=arm,candidate=name,predictive_spec=lock['predictive_spec'],
                         operating_spec=definition,matched_outer_folds=folds)
    if all(selected) and folds:
        return score
    lock.update(status='inconclusive',reason='Incomplete or unmatched outer operating specification')
    return None


def assess(y,cells,locks):
    def action(frame,lock):
        d,_,k = op.actions(frame,lock)
        return d,k
    base = locks['pool']
    actions = {key:action(f,base) for key,f in cells.items()}
    pairs = [('average.full','full.full'),('average.average','full.average'),
             ('full.average','full.full'),('average.average','average.full'),('average.average','full.full')]
    if None in locks['local']:
        return dict(status='inconclusive',reason='Unsupported replica cut')
    for j,local in enumerate(locks['local']):
        # Same score stream for both sides of every isolated cut comparison.
        prior = f'fold{j}.local'
        actions[prior] = action(cells['full.full'],local)
        changed = dict(local)
        for field in ('class_cut','confidence','cut'):
            changed[field] = base[field]
            key = f'fold{j}.{field}'
            actions[key] = action(cells['full.full'],changed)
            pairs.append((prior,key))
            prior = key
        key = f'fold{j}.joint_reference'
        actions[key] = action(cells['average.average'],local)
        pairs.append((key,'full.full'))
    report = transfer_statistics(y,actions,pairs)
    full_decision,_,_ = op.actions(cells['full.full'],dict(base,class_cut=locks['full_class_cut'],cut=0.))
    reference_recall = float(full_decision[y==1].mean())
    report['full_refit_full_coverage_recall'] = reference_recall
    if report['cells']['full.full']['effective_recall'] < reference_recall-.02:
        report['status'] = 'failed'
    report['tested_policy'] = base
    report['scope'] = locks['scope']
    if report['status']=='cleared':
        report['status'] = 'cleared for matched specification only'
    return report


def transfer_statistics(y,actions,pairs):
    # Each contrast is linear in weighted counts with fixed class-stratum sizes.
    pos = y.mean()
    columns = {}
    for name,(d,k) in actions.items():
        columns[name] = np.column_stack([k,k*(y==1)/pos,k*(y==0)/(1-pos),
            np.where(k,np.where(d>y,1.,np.where(d<y,2.,0.)),.25),k*(d==1)*(y==1)/pos])
    matrix = []
    for left,right in pairs:
        a,b = actions[left],actions[right]
        matrix.append(np.column_stack([columns[right]-columns[left],a[0]!=b[0],a[1]!=b[1]]))
    # Collapse identical row contributions; shared stratified bootstrap weights retain pairing.
    unique,inv = np.unique(np.hstack(matrix),axis=0,return_inverse=True)
    obs = np.mean(np.hstack(matrix),axis=0).reshape(-1,7)
    draws = np.array([np.bincount(inv,weights=w,minlength=len(unique))@unique/len(y)
                      for w in op.stratified_row_weights(y,np.zeros(len(y),int),12000,4504)])
    lo,hi = np.quantile(draws,[.025,.975],axis=0).reshape(2,-1,7)
    def passes(a,b):
        return (all(a[:4]>-np.array([.05,.05,.05,.005])) and all(b[:4]<np.array([.05,.05,.05,.005]))
                and a[4]>=-.02 and all(b[5:]<=.1))
    summaries = {key:op.summary(y,d,k) for key,(d,k) in actions.items()}
    failed = not all(op.floors(v) for v in summaries.values())
    uncertain = False
    results = {}
    for i,(left,right) in enumerate(pairs):
        failed |= not passes(obs[i],obs[i])
        uncertain |= not passes(lo[i],hi[i])
        flips = {}
        for label in (0,1):
            for kind,(a,b) in zip(('decision','retain'),zip(actions[left],actions[right])):
                flips[f'{label}.{kind}'] = [int(sum((y==label)&(a==0)&(b==1))),int(sum((y==label)&(a==1)&(b==0)))]
        results[left+' -> '+right] = dict(delta=obs[i],lower=lo[i],upper=hi[i],flips=flips)
    return dict(status='failed' if failed else 'inconclusive' if uncertain else 'cleared',cells=summaries,
                contrasts=results,columns=['coverage','positive_retention','negative_retention','loss',
                                          'effective_recall','decision_flips','retention_flips'])


def sensitivity(run, ordering, history, protocol, policies, prior=None):
    if any(ordering.values()):
        folds,train_y,held_index,outcomes = transfer_split()
    results = {}
    pending = {}
    for arm,names in ordering.items():
        filename = 'transfer_lock_'+arm
        native_name = 'formula' if arm=='glass' else 'meta'
        native_lock = dict(candidate=native_name,status='inconclusive',freeze='unresolved',
                           reason='Complete compatible native transfer evidence unavailable')
        def publish(body):
            if prior is None:
                op.records.write_run_record(run,filename,body)
            run_id = run.run_id if prior is None else run
            saved = op.records.read_run_record(run_id,filename,root=op.reg.ROOT)
            require(saved['content_sha256']==op.records.content_digest(body),'Transfer lock authentication')
        if not names:
            results[arm] = dict(status='no qualifying challenger',additional_fits=0,native=native_lock)
            continue
        name = names[0]
        checkpoint = op.records.read_run_record(run,filename,root=op.reg.ROOT) if prior is not None else None
        folder = n.LOGS/'holdout_cache'/arm
        missing = [f'{stage}_{e["producer"]}' for stage,entries in history[arm]['ledger'].items() if stage!='meta'
                   for e in entries if not (folder/f'{stage}_{e["producer"]}'/'scores.npz').is_file()]
        if checkpoint and checkpoint.get('missing'):
            missing = checkpoint['missing']
        if missing:
            body = dict(priority=names,missing=missing,reason='Registered producer cache unavailable')
            publish(body)
            results[arm] = dict(status='inconclusive',additional_fits=0,native=native_lock,**body)
            continue
        try:
            train,hosts = frozen_frames(arm,history[arm],train_y,held_index)
        except FileNotFoundError as exc:
            body = dict(priority=names,missing=[str(exc.filename)],reason='Registered producer cache unavailable')
            publish(body)
            results[arm] = dict(status='inconclusive',additional_fits=0,native=native_lock,**body)
            continue
        expected = {folds[f'{arm}.{j}']['locks'][name].get('selected',name) for j in range(5)}
        if len(expected)!=1:
            raise ValueError('Accepted predictive specification varies; compatibility requires review')
        budget = TransferBudget(protocol,checkpoint['fits'] if checkpoint else None)
        if checkpoint:
            budget.replay_stop = checkpoint['stopped_at']
        with threadpool_limits(limits=1):
            gate = dict(status='not applicable')
            if name=='linear':
                if checkpoint:
                    gate = checkpoint['gate']
                else:
                    ids = n.FoldPlan.build(train.y,3,42).fold_id
                    try:
                        gate = diag.slope_gate(diag.state_calibration(train),
                                               [diag.state_calibration(train[ids==j]) for j in range(3)])
                    except (FloatingPointError,np.linalg.LinAlgError) as exc:
                        gate = dict(status='unresolved',failure=str(exc))
            def prepare_matched(candidate, spec, fit_budget):
                if 'failure' in gate:
                    return dict(status='inconclusive',reason=gate['failure']),None
                try:
                    lock,score = prepare(candidate,train,history[arm],protocol['policy'],spec,fit_budget,gate)
                except (TransferFitFailure,TimeoutError) as exc:
                    return dict(status='inconclusive',reason=str(exc)),None
                return lock,match(arm,candidate,policies,lock,score)

            locked,score = prepare_matched(name,expected.pop(),budget)
            native_score = None
            if (name=='normalized' and budget.counts['replica.formula']==5 and not budget.stopped_at
                    and not any('failure' in v for v in budget.entries.values() if isinstance(v,dict))):
                native_lock,native_score = prepare_matched('formula','formula',TransferBudget(protocol,budget.entries))
            elapsed = checkpoint['seconds'] if checkpoint else perf_counter()-budget.started
            if elapsed>=budget.seconds:
                locked,score = dict(status='inconclusive',reason='Transfer time budget exhausted'),None
                native_lock,native_score = locked,None
            body = dict(candidate=name,priority=names,gate=gate,locks=locked,native_lock=native_lock,fits=budget.entries,
                        protocol=op.reg.DIGEST,parent=op.SEAL,
                        counts=dict(budget.counts),stopped_at=budget.stopped_at,seconds=elapsed,source=history[arm]['content_sha256'],
                        holdout_ids=history[arm]['split']['holdout_ids'])
            publish(body)
            pending[arm] = (hosts,locked,score,native_lock,native_score)
        results[arm] = dict(candidate=name,additional_fits=sum(budget.counts.values()),
                            reused_upstream_checkpoints=sum(len(v) for k,v in history[arm]['ledger'].items() if k!='meta'),
                            reused_full_formula=int(name=='normalized'),counts=dict(budget.counts),seconds=elapsed)

    # Both arms use the same held-out rows. Authenticate every allocated lock before either arm scores.
    prior_results = (op.records.read_run_record(run,'operating_handoff',root=op.reg.ROOT)['transfer']
                     if prior and pending else {})
    for arm,(hosts,locked,score,native_lock,native_score) in pending.items():
        with threadpool_limits(limits=1):
            start = perf_counter()
            cells = score(hosts) if score else None
            native_cells = native_score(hosts) if native_score else None
            seconds = prior_results[arm]['scoring_seconds'] if prior else perf_counter()-start
            require(np.isfinite(seconds) and seconds>=0,'Invalid transfer scoring time')
            result = results[arm]
            result['scoring_seconds'] = seconds
            result['seconds'] += seconds
            if result['seconds']>=protocol['budget']['seconds']['transfer_per_upstream']:
                locked = native_lock = dict(status='inconclusive',reason='Transfer time budget exhausted')
                cells = native_cells = None
            if cells is not None:
                locked = assess(outcomes(),cells,locked)
            if native_cells is not None:
                native_lock = assess(outcomes(),native_cells,native_lock)
            native = dict(native_lock,candidate='formula' if arm=='glass' else 'meta')
            if native['status']!='cleared for matched specification only':
                native['freeze'] = 'unresolved'
            result.update(locked,native=native)
    return results
