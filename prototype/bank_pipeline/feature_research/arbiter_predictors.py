"""PR 45 fitting-local predictive selection. Outer targets arrive without labels."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, fbeta_score

from feature_research import linear_arbiter as linear, stage4_comparators as comp, stage4_nested as n

BASE = (.01, False, False, False)  # penalty, balanced weighting, sigmoid, route slopes
EPS = 1e-12


def full_cut(y, score):
    y, score = np.asarray(y), np.asarray(score)
    if len(score) != len(y) or not np.isfinite(score).all():
        raise ValueError("Incomplete decision scores")
    def order(cut):
        d = score >= cut
        return int(np.count_nonzero(d & (y == 0)) + 2 * np.count_nonzero(~d & (y == 1))), -int(np.count_nonzero(d & (y == 1)))
    return min(n.CLASS_THRESHOLDS, key=order)


def cost(y, d):
    return float(np.mean(np.where(d > y, 1, np.where(d < y, 2, 0))))


def scalar(scores, cut):
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite scalar predictions")
    return dict(ranking=scores, decision=(scores >= cut).astype('i1'), confidence=np.abs(scores-cut))


def formula(model, rows, normalized):
    trace = np.empty((len(rows), 3, 2))
    d, s, _, c = n.meta_arbiter(*comp.FORMULA._voters(rows), model['lr'], model['ebm'], model['weights'],
                                allow_abstain=False, return_confidence=True,
                                glass_base_rate=rows.router_base_rate.to_numpy(), contribution_trace=trace)
    frame = pd.DataFrame(dict(ranking=s, decision=d, confidence=c), index=rows.index)
    terms = trace[:, :, 0]
    if normalized:
        frame, terms = comp.normalized(rows, model, frame)
    return dict(**{col: frame[col].to_numpy() for col in frame}, terms=terms)


def balance_ridge(x, state, y, penalty, anchor):
    """Weighted counterpart of PR43 ridge, with the same constraints and tolerances."""
    w = n.BalancedWeights.balanced(y).vector
    w = w / w.sum()
    size = 3 if anchor is None else 9

    def objective(beta):
        slopes = beta[1:].reshape(-1, 3)
        z = linear.logits(beta, (x, state))
        r = w * (expit(z) - y)
        g = x * r[:, None]
        grad = g.sum(axis=0) if anchor is None else np.stack([g[state == i].sum(axis=0) for i in range(3)])
        loss = w @ (np.logaddexp(0., z) - y*z) + penalty/2 * np.sum(slopes**2)
        grad = grad.reshape(slopes.shape) + penalty * slopes
        if anchor is not None:
            delta = slopes - anchor[1:]
            loss += np.sum(delta**2)/2
            grad += delta
        return loss, np.r_[r.sum(), grad.ravel()]

    fit = minimize(objective, np.zeros(size+1), jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] + [(0, None)]*size,
                   options=dict(maxiter=500, gtol=1e-6, ftol=1e-12))
    if not fit.success or not np.isfinite(fit.x).all():
        raise linear.FitFailure(str(fit.message))
    return fit.x, int(fit.nit)


def choose(specs, stats):
    best_ap = max(stats[s]['ap'] for s in specs)
    tied = [s for s in specs if best_ap - stats[s]['ap'] <= EPS]
    # The calibration exception compares only maps sharing the same base logits.
    for mapped in tuple(tied):
        raw = (*mapped[:2], False, mapped[3])
        if mapped[2] and raw in tied and stats[raw]['brier'] is not None:
            if (stats[raw]['brier'] - stats[mapped]['brier'] >= .005 and
                    stats[mapped]['loss'] <= stats[raw]['loss'] + .005):
                tied.remove(raw)
    best_loss = min(stats[s]['loss'] for s in tied)
    tied = [s for s in tied if stats[s]['loss'] - best_loss <= EPS]
    return min(tied, key=lambda s: (s[3], sum(i != j for i,j in zip(s,BASE)), s[1],
                                    s[2], linear.PENALTIES.index(s[0])))


def spec_name(spec):
    lam, bal, sig, route = spec
    return f"l{lam:g}_w{int(bal)}_s{int(sig)}_r{int(route)}"


def trial_stats(spec, y, scores, ids):
    cut = full_cut(y, scores)
    action = scores >= cut
    return dict(ap=float(average_precision_score(y,scores)), loss=cost(y,action),
                       cut=cut, brier=float(brier_score_loss(y,scores)) if spec[2] or not spec[1] else None,
                       f2=float(np.mean([fbeta_score(y[ids==j],scores[ids==j]>=.5,beta=2,
                                                     zero_division=0) for j in range(3)])),
                       folds=[cost(y[ids==j],action[ids==j]) for j in range(3)])


def select_linear(screen, stats, gate_status, support):
    """Run the same conditional trial order against live or sealed fitting-local scores."""
    attempted = []
    def visit(spec):
        attempted.append(spec)
        screen(spec)
    singles = [(lam,False,False,False) for lam in linear.PENALTIES] + [
        (.01,True,False,False), (.01,False,True,False)]
    for spec in singles:
        visit(spec)
    info = dict(route_trigger=gate_status, route_support=support)
    if BASE not in stats:
        return None, dict(**info, unavailable="missing Linear baseline")
    base = stats[BASE]
    def passed(spec):
        s = stats[spec]
        return s['loss'] <= base['loss']+.005 and (s['ap'] >= base['ap']+.005 or
                (spec[2] and base['brier']-s['brier'] >= .005 and s['ap'] >= base['ap']-.005))
    eligible = [s for s in singles if s != BASE and s in stats and passed(s)]
    levels = list(BASE)
    for i in range(3):
        passing = [s for s in eligible if s[i] != BASE[i]]
        if passing:
            levels[i] = choose(passing,stats)[i]
    combo = tuple(levels)
    if combo not in singles:
        visit(combo)
        if combo in stats and passed(combo):
            eligible.append(combo)
    global_spec = choose([BASE,*eligible],stats)
    selected = global_spec
    info.update(route_support=support, global_selected=spec_name(global_spec), eligible=[spec_name(s) for s in eligible])
    penalties = [s for s in singles[:4] if s in stats]
    info['historical_f2_winner'] = spec_name(max(penalties,key=lambda s:stats[s]['f2']))
    if support and gate_status == 'met':
        route = (*global_spec[:3], True)
        visit(route)
        if route in stats:
            a,b = stats[route],stats[global_spec]
            if (a['ap']-b['ap'] >= .005 and b['loss']-a['loss'] >= .005 and
                    sum(i>j for i,j in zip(b['folds'],a['folds'])) >= 2):
                selected = route
    info['incomplete'] = len(stats) != len(attempted) or (support and gate_status=='unresolved')
    info['selected'] = spec_name(selected)
    return selected, info


def linear_partition(train, target, ids, budget, save, old, gate):
    y = train.y.to_numpy()
    cache, fits, stats, raw_streams = {}, {}, {}, {}
    trials = {}
    failed = {}
    def predict(fit, test, tag, spec):
        lam, bal, _, route = spec
        key = tag, lam, bal, route
        if key in failed:
            raise linear.FitFailure(failed[key])
        if key in cache:
            return cache[key]
        thresholds = linear.cuts(fit)
        data = linear.evidence(fit, thresholds)
        anchor = None
        if route:
            anchor = predict(fit, test, tag, (lam, bal, False, False))[1]
        prior = old.get('route' if route else 'global', {})
        field = 'beta'
        if not route and prior.get('penalty') != lam and old.get('route', {}).get('penalty') == lam:
            prior = old['route']
            field = 'global_anchor'
        if (tag == 'outer' and not bal and prior.get('penalty') == lam and
                np.array_equal(prior['thresholds'], thresholds) and
                (not route or np.array_equal(prior['global_anchor'], anchor))):
            beta = np.asarray(prior[field])
            nit = prior['iterations'] if field=='beta' else None
            source = 'PR43 corrected outer coefficients'
        else:
            solver = balance_ridge if bal else linear.ridge
            try:
                beta, nit = budget.fit('ridge', str(key), solver, *data, fit.y.to_numpy(), lam, anchor)
            except (RuntimeError, ValueError) as exc:
                failed[key] = str(exc)
                raise
            source = 'new'
        if not np.isfinite(beta).all() or min(beta[1:]) < 0:
            raise linear.FitFailure("Invalid nonnegative coefficient vector")
        x, state = linear.evidence(test, thresholds)
        slopes = beta[1:] if not route else beta[1:].reshape(3,3)[state]
        terms = x * slopes
        fits[str(key)] = dict(thresholds=thresholds, beta=beta.tolist(), iterations=nit, source=source,
                              positives=int(fit.y.sum()), rows=len(fit))
        cache[key] = beta[0]+terms.sum(axis=1), beta, terms
        return cache[key]

    def map_score(key, z, labels, target_logits):
        cal = budget.fit('maps', key, linear.PlattCalibrator().fit, z, labels, nondecreasing=True)
        if not np.isfinite([cal.a_,cal.b_]).all() or cal.a_ > 0:
            raise linear.FitFailure("Invalid sigmoid")
        fits[key] = dict(slope=-cal.a_, intercept=-cal.b_)
        return cal.predict(target_logits)

    def screen(spec):
        key = spec_name(spec)
        raw, scores = np.empty(len(y)), np.empty(len(y))
        try:
            for j in range(3):
                fit, test = train[ids != j], train[ids == j].drop(columns='y')
                z, _, _ = predict(fit, test, str(j), spec)
                raw[ids == j] = z
                if spec[2]:
                    sub = n.FoldPlan.build(fit.y,3,43).fold_id
                    local = np.empty(len(fit))
                    for h in range(3):
                        local[sub == h] = predict(fit[sub != h],fit[sub == h].drop(columns='y'),
                                                  f'{j}.{h}',spec)[0]
                    save(f'{key}.sub{j}', dict(logit=local, fold=sub))
                    scores[ids == j] = map_score(f'{key}.map{j}',local,fit.y,z)
                else:
                    scores[ids == j] = expit(z)
            stats[spec] = trial_stats(spec,y,scores,ids)
            cut = stats[spec]['cut']
            trials[key] = stats[spec]
            raw_streams[spec] = raw
            save(f'{key}.inner',dict(logit=raw, **scalar(scores,cut)))
        except (linear.FitFailure, RuntimeError, ValueError, FloatingPointError) as exc:
            if isinstance(exc, TimeoutError):
                raise
            trials[key] = dict(failure=str(exc))

    support = all(int(sum((train.route == state) & (y == label))) >= 20
                  for state in linear.STATES for label in (0,1))
    selected, info = select_linear(screen,stats,gate['status'],support)
    info.update(trials=trials, fits=fits)
    if selected is None:
        return info
    try:
        z, _, terms = predict(train,target,'outer',selected)
        if selected[2]:
            p = map_score('outer_map',raw_streams[selected],y,z)
            fits['outer_map'].update(logits_sha256=n._array_digest(raw_streams[selected]),
                                     labels_sha256=n._array_digest(y))
        else:
            p = expit(z)
    except (linear.FitFailure,RuntimeError,ValueError) as exc:
        return dict(**info, unavailable=str(exc))
    cut = stats[selected]['cut']
    save('linear.outer',dict(**scalar(p,cut),logit=z,terms=terms))
    return dict(**info, inner_key=spec_name(selected)+'.inner', cut=cut,
                probability=bool(selected[2] or not selected[1]))
