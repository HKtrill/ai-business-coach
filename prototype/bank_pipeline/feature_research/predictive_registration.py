"""PR 46 Commit 3, Step 3A: register and authenticate the prospective predictive-arbitration procedure.

``research_logs/pr46/predictive_arbitration_v1.json`` (version 1.0.0) is the registration. Its canonical SHA-256 is
pinned here (``REGISTRATION_SHA256``). This module checks it against everything it binds:

- the comparison specification, protocol 1.0.1, the Step 2B registration and its supplement, through their pinned
  readers;
- the accepted Step 2A records, and the accepted Step 2B records with their shared binding
  (``stage_value.run_records``);
- the PR 45 receipts it names (final upstream inputs, predictive seal, full coverage), as records only;
- the population identities, including the Stage I/O fingerprint of the PR 45 receipt;
- eligibility: the registered dispositions and gaps must equal the authenticated decision table. Every component's
  directions and gaps must advance for its arm. No stopped direction, and no stopped evidence block, may be used;
- the exact fit tree, recomputed from the component primitives, against the registered tree and caps;
- the fixed-sequence companion chains, labels and carry candidates;
- the raw Stage 3 contract at records level (bound arrays, producer pins, serving-model methods), and the
  ``anchored_fusion`` constants, inputs, fitted-quantity counts and trace sizes against the registration.

It opens no model artifact, prediction archive or test row, and fits nothing.

CLI:

- ``--check`` prints the evidence as JSON and writes nothing.
- ``--register`` also writes one write-once ``c3_*`` run with the record ``predictive_registration``.
- ``--verify RUN_ID`` recomputes that record and requires the identical content digest.
- ``--tree`` prints the fit tree and accounting table.
"""
import argparse
import json
from math import inf

from feature_research import anchored_fusion as A, arbiter_baseline as B, arbiter_registration as protocol_registration
from feature_research import stage4_nested as nested, stage_value as S, stage_value_inputs as V
from feature_research.arbiter_refinement import canonical
from shared.stage3.estimator import Stage3ServingModel

records, require = V.records, V.require
ROOT = V.ROOT                                              # research_logs/pr46
PR45 = protocol_registration.ROOT                          # research_logs/pr45
REGISTRATION = ROOT / 'predictive_arbitration_v1.json'
REGISTRATION_SHA256 = 'c3832be24cc985509b27449bca2acecbdda8ad8e6dd562993a2ea65b51282300'
ID, VERSION, NAME = 'pr46_predictive_arbitration', '1.0.0', 'predictive_registration'
STEP2B = dict(run='c2_20261205_190212',
              stage_value='f16e28194806609ad8d86e34c094eb3bb41cd603c4381029c946b9f9e1f9b3dc',
              voter_recovery='05d0e8cd243fee6623d3a3f0fc8c2b7bec0cc7611046db100ba1912b325823e0',
              headroom='5a0e00faa289b03e0fbe069d52182c5e1db3bb8d50a6044ae347168e6702fccb',
              decision_table='65cb722650d316435bb22cd4119fd52bb96b9dd4c2631f5138f0efc4c4d9b289',
              step2b_runtime='fa0124e38037f815543f751b83b316bc04c18954aee4062a9ffac9837bbe480f')
ARMS = ('glass', 'blackbox')
GAPS = ('G1', 'G2', 'G3', 'G4')
CONTRACT_FIELDS = ('stream', 'arms', 'producer', 'semantics', 'training_alignment', 'new_row_alignment', 'availability',
                   'identity', 'feature_ordering', 'invalid_inputs', 'stage4_compatibility', 'reload', 'trace',
                   'prohibited', 'validation')
FITS = dict(estimator_fits=0, calibration_fits=0, upstream_fits=0, test_rows_read=0, artifacts_opened=0,
            archives_opened=0)
CODE = tuple(dict.fromkeys((*S.CODE, 'feature_research/anchored_fusion.py',
                            'feature_research/predictive_registration.py',
                            'research_logs/pr46/predictive_arbitration_v1.json')))
CLAIM = ('Fit-free, outcome-free registration of the Step 3B procedure. It reads accepted records only and selects, '
         'adopts and freezes nothing.')


# --------------------------------------------------------------------------- registration and parents
def registration(path=REGISTRATION):
    """The registration, refused unless its canonical digest is the pinned one."""
    value = json.loads(path.read_text(encoding='utf-8'))
    require(canonical(path) == REGISTRATION_SHA256,
            'Changed predictive-arbitration registration: register a new version')
    require(value['id'] == ID and value['version'] == VERSION, 'Registration identity')
    return value


def governing(p):
    """The four governing files through their own pinned readers."""
    g = p['governing']
    spec = B.comparison()
    proto = protocol_registration.protocol()
    step2b = V.registration()
    supplement = S.supplement()
    for key, digest, version in (('comparison_specification', B.COMPARISON_SHA256, spec['version']),
                                 ('protocol', protocol_registration.DIGEST, proto['version']),
                                 ('step2b_registration', V.REGISTRATION_SHA256, step2b['version']),
                                 ('step2b_supplement', S.SUPPLEMENT_SHA256, supplement['version'])):
        require(g[key]['canonical_sha256'] == digest and g[key]['version'] == version, 'Governing file ' + key)
    return {key: dict(version=g[key]['version'], canonical_sha256=g[key]['canonical_sha256']) for key in g}


def parents(p, parent_root=ROOT, pr45_root=PR45):
    """Step 2A and Step 2B records against their accepted pins, then the PR 45 receipts this registration names."""
    pa = p['parents']
    require(pa['step2a'] == dict(S.STEP2A), 'Step 2A parent differs from the accepted pins')
    require(pa['step2b'] == STEP2B, 'Step 2B parent differs from the accepted pins')
    step2a = {k: records.read_run_record(S.STEP2A['run'], k, root=parent_root) for k in V.CONTENT}
    for k, rec in step2a.items():
        require(rec['content_sha256'] == S.STEP2A[k] and rec['run']['run_id'] == S.STEP2A['run'], 'Step 2A record ' + k)
    step2b = S.run_records(STEP2B['run'], root=parent_root)
    for k in (*S.RECORDS, S.RUNTIME):
        require(step2b[k]['content_sha256'] == STEP2B[k], 'Step 2B record ' + k)
    pr45 = {}
    for name, pin in pa['pr45'].items():
        rec = records.read_run_record(pin['run'], name, root=pr45_root)
        require(rec['content_sha256'] == pin['content_sha256'], 'PR 45 record ' + name)
        pr45[name] = rec
    require((pa['pr45']['final_upstream_inputs']['run'], 'final_upstream_inputs',
             pa['pr45']['final_upstream_inputs']['content_sha256']) == tuple(B.UPSTREAM), 'PR 45 upstream receipt')
    boundary = step2a[V.BOUNDARY]
    seal, full = pa['pr45']['predictive_seal'], pa['pr45']['full_coverage']
    require(boundary['parents']['commit3'] == dict(run=seal['run'], predictive_seal=seal['content_sha256'],
                                                   full_coverage=full['content_sha256']), 'Commit 3 parents of Step 2A')
    require(boundary['bound']['seal']['record'] == f"{seal['run']}/predictive_seal" and
            boundary['bound']['seal']['content_sha256'] == seal['content_sha256'] and
            boundary['bound']['seal']['file'] == seal['file'] == pr45['predictive_seal']['predictions']['file'],
            'Bound PR 45 seal')
    return step2a, step2b, pr45


def population(p, boundary, upstream):
    """Every registered training identity equals the Step 2A replay, V.EXPECTED and the accepted PR 45 receipt."""
    pop, verified, accepted = p['population'], boundary['population']['verified'], upstream['population']
    for key, value in V.EXPECTED.items():
        require(pop[key] == value == verified[key] == accepted[key], 'Training identity ' + key)
    require(pop['stage_io_split_fingerprint'] == accepted['stage_io_split_fingerprint'], 'Stage I/O fingerprint')
    require(set(pop) == set(V.EXPECTED) | {'stage_io_split_fingerprint'}, 'Registered population keys')
    return dict(pop)


# --------------------------------------------------------------------------- eligibility
def _components(p, arm):
    return {k: c for k, c in p['components'][arm].items() if isinstance(c, dict)}


def eligibility(p, summary):
    """The registered dispositions and gaps are the accepted decision table's. Every component advances, and nothing
    stopped is used: no stopped direction, no stage3_raw without R4, and no added block where Step 2B stopped them."""
    out = {}
    for arm in ARMS:
        table = summary['arms'][arm]
        directions = table['directions']
        require(p['dispositions'][arm] == directions, f'{arm}: registered dispositions differ from the decision table')
        gaps = dict({g: table[g] for g in GAPS}, **table['hypotheses'])
        require(p['dispositions']['gaps'][arm] == gaps, f'{arm}: registered gaps differ from the decision table')
        require(set(p['directions'][arm]) == set(directions), f'{arm}: every direction needs a registered use')
        used, named = set(), {}
        for name, c in _components(p, arm).items():
            if c.get('applicable') is False:
                continue
            for d in c['directions']:
                require(directions[d].startswith('advance'), f'{arm}.{name}: {d} does not advance ({directions[d]})')
                used.add(d)
            for g in c['gaps']:
                require(table[g] == 'supported', f'{arm}.{name}: gap {g} is {table[g]}')
            named[name] = dict(directions=c['directions'], gaps=c['gaps'])
        stopped = sorted(d for d, v in directions.items() if v == 'stop')
        require(not used & set(stopped), f'{arm}: a stopped direction is used')
        for d in stopped:
            require(p['directions'][arm][d].startswith('stopped'), f'{arm}: {d} must be registered as stopped')
        raw = [name for name, c in _components(p, arm).items() if c.get('anchor') == 'stage3_raw']
        raw += ['simple_reference'] if 'stage3_raw' in p['simple_reference']['members'][arm] else []
        r4 = directions['R4_raw_stage3_evidence'].startswith('advance')
        require(r4 or not raw, f'{arm}: stage3_raw used although R4 is {directions["R4_raw_stage3_evidence"]}')
        require((arm in p['raw_stage3_contract']['arms']) == bool(raw), f'{arm}: raw Stage 3 contract arms')
        added = p['evidence']['blocks'][arm]['added']
        require(not (table['stops']['added_evidence_blocks'] and added), f'{arm}: added evidence blocks are stopped')
        require(added == (['stage3_raw'] if raw else []), f'{arm}: registered added evidence')
        out[arm] = dict(components=named, used=sorted(used), stopped=stopped, stage3_raw=sorted(raw),
                        added_evidence=added, stops=table['stops'])
    return out


# --------------------------------------------------------------------------- fit tree
def fit_tree(p):
    """The exact per-arm tree recomputed from partitions x inner folds x specs, against the registered tree and caps."""
    b = p['budget']
    P, J, K = b['partitions'], b['inner_folds'], b['specs']
    require((P, J, K) == (5, nested.INNER_FOLDS, len(A.LAMBDAS)), 'Budget primitives')
    tree = {}
    for arm in ARMS:
        out, total, calibration = {}, 0, 0
        for name, c in _components(p, arm).items():
            if c.get('applicable') is False:
                require(c['fits'] == 0, f'{arm}.{name}: an inapplicable control charges no fit')
                out[name] = dict(total=0)
                continue
            specs = K if c['specs'] == 'candidate_space' else 1
            require(c['inner']['specs'] == specs and c['inner']['per_spec'] in (0, J), f'{arm}.{name}: inner fits')
            entry = dict(inner=P * c['inner']['per_spec'] * specs, outer=P * c['outer'])
            if c['inner'].get('reuse'):
                require(c['inner']['per_spec'] == 0 and c['specs'] == 'lam = inf', f'{arm}.{name}: reuse')
                entry['cache_hits'] = P * J
            calibration += P * c['calibration']
            entry['total'] = entry['inner'] + entry['outer'] + P * c['calibration']
            out[name] = entry
            total += entry['total']
        out['calibration'] = dict(total=calibration)
        out['total'] = total
        require(total <= b['caps'][arm], f'{arm}: {total} fits exceed the cap {b["caps"][arm]}')
        require(b['unused'][arm] == b['caps'][arm] - total, f'{arm}: unused budget')
        tree[arm] = out
    require(tree == b['tree'], 'Registered fit tree differs from its components')
    require(b['seconds']['fits_per_arm'] * len(ARMS) + b['seconds']['evaluation'] <= b['seconds']['total'] <= 7200,
            'Time caps')
    return tree


def accounting(p, tree=None):
    """Rows of the fit accounting table: arm, component, inner, outer, calibration, cache hits, total and cap."""
    tree = tree or fit_tree(p)
    rows = []
    for arm in ARMS:
        for name, c in _components(p, arm).items():
            e = tree[arm][name]
            rows.append(dict(arm=arm, component=name, role=c['role'], inner=e.get('inner', 0), outer=e.get('outer', 0),
                             calibration=0, cache_hits=e.get('cache_hits', 0), total=e['total']))
        rows.append(dict(arm=arm, component='total', role='', inner=sum(r['inner'] for r in rows if r['arm'] == arm),
                         outer=sum(r['outer'] for r in rows if r['arm'] == arm), calibration=0,
                         cache_hits=sum(r['cache_hits'] for r in rows if r['arm'] == arm), total=tree[arm]['total'],
                         cap=p['budget']['caps'][arm]))
    return rows


# --------------------------------------------------------------------------- code constants and the raw contract
def constants(p):
    """The registered procedure equals the code that Step 3B will execute."""
    pr = p['procedure']
    lams = tuple(inf if v == 'inf' else v for v in pr['candidate_space']['lam'])
    solver = pr['estimation']['solver']
    require(pr['transforms']['EPS'] == A.EPS and tuple(pr['transforms']['quantiles']) == A.QUANTILES, 'Transforms')
    require(lams == A.LAMBDAS, 'Candidate space')
    require(solver['method'] == 'L-BFGS-B' and {k: solver[k] for k in A.SOLVER} == A.SOLVER, 'Solver')
    for arm in ARMS:
        comps = _components(p, arm)
        anchor = A.ANCHORS[arm]
        require(comps['C']['anchor'] == comps['F']['anchor'] == anchor, f'{arm}: anchors')
        require(comps['C']['inputs'] == [anchor, *A.SUPPLEMENTAL], f'{arm}: C inputs')
        require(comps['F']['inputs'] == [anchor] and comps['F']['kind'] == 'anchor_only',
                f'{arm}: F reads its anchor alone (anchor-only kind)')
    a0 = _components(p, 'glass')['A0']
    require(a0['anchor'] == A.ABLATION_ANCHOR['glass'] and a0['inputs'] == [a0['anchor'], *A.SUPPLEMENTAL],
            'GLASS ablation anchor and inputs')
    trace = p['traceability']['glass']
    require(trace['row_trace'] == {k: dict(numeric=len(A.TRACE[k]), text=len(A.TEXT[k]), flags=len(A.FLAGS[k]))
                                   for k in A.KINDS}, 'Row trace sizes')
    require(trace['model_quantities']['kinds'] == A.COUNTS, 'Fitted-quantity counts')
    family = p['family']
    require(family['m'] == len(family['slots']) == len(ARMS) * 2 * 2 and
            sorted(family['slots']) == sorted(f'{a}.{r}.{e}' for a in ARMS for r in 'AB' for e in ('ap', 'loss')),
            'Primary family')
    seeds = p['nesting']['seeds']
    require(seeds['inner_folds'] == nested.INNER_SEED and seeds['bootstrap'] == S.SEED, 'Seeds')
    require(f'{S.REPLICATES:,} replicates, seed {S.SEED}' in family['draws'], 'Bootstrap draws')
    return dict(EPS=A.EPS, quantiles=list(A.QUANTILES), lam=[str(v) for v in A.LAMBDAS], solver=dict(A.SOLVER),
                anchors=dict(A.ANCHORS), ablation=dict(A.ABLATION_ANCHOR), supplemental=list(A.SUPPLEMENTAL),
                row_trace={k: len(A.TRACE[k]) for k in A.KINDS}, counts=A.COUNTS, family=family['m'],
                inner_seed=nested.INNER_SEED, bootstrap=dict(seed=S.SEED, replicates=S.REPLICATES))


def chains(p):
    """The fixed-sequence chains. Each Route A slot is followed by C vs F, then C vs S* of its endpoint, then (arms
    with A0) C vs A0; Route B slots have none. The comparators are never primary slots or carry candidates."""
    family = p['family']
    chain = family['chains']
    require(sorted(chain) == sorted(family['slots']), 'Every primary slot heads exactly one chain')
    for slot, steps in chain.items():
        arm, route, endpoint = slot.split('.')
        expected = []
        if route == 'A':
            expected = ['C vs F', 'C vs S*_AP' if endpoint == 'ap' else 'C vs S*_L']
            expected += ['C vs A0'] if 'A0' in _components(p, arm) else []
        require(steps == expected, f'{slot}: registered chain order')
    labels = family['labels']
    require(labels['complementary_voter_value']['requires'] == ['C vs F'] and
            labels['added_stage4_value']['requires'] == ['C vs F', 'C vs S*'] and
            labels['new_evidence']['arms'] == [arm for arm in ARMS if 'A0' in _components(p, arm)] and
            labels['new_evidence']['requires'] == ['C vs A0'], 'Companion labels')
    prerequisites = labels['new_evidence']['tested_after']
    require(prerequisites == ['route A slot', 'C vs F', 'C vs S*'], 'New-evidence prerequisites')
    for slot, steps in chain.items():          # C vs A0 is reached only through every registered predecessor
        if 'C vs A0' in steps:
            require(slot.split('.')[1] == 'A' and [step.split('_')[0] for step in steps[:-1]] == prerequisites[1:]
                    and steps[-1] == 'C vs A0', f'{slot}: C vs A0 must follow C vs F and C vs S*')
    require(p['carry']['candidates'] == ['C', 'B'], 'Only C and B can be carried')
    return dict(chains=chain, labels=sorted(labels), carry=p['carry']['candidates'])


def raw_contract(p, boundary):
    """Records-level validation of the raw Stage 3 inference contract (no artifact is opened)."""
    c = p['raw_stage3_contract']
    for field in CONTRACT_FIELDS:
        require(c.get(field), 'Raw Stage 3 contract lacks ' + field)
    roles, arrays = boundary['producers']['roles'], boundary['bound']['seal']['arrays']
    rows = p['population']['train_rows']
    producers = {}
    for arm in c['arms']:
        pin, got = c['producer'][arm], roles[V.ROLES[arm]['stage3']]
        require(pin['role'] == V.ROLES[arm]['stage3'] and
                (pin['path'], pin['sha256'], pin['bytes']) == (got['path'], got['sha256'], got['bytes']),
                f'{arm}: Stage 3 producer pin')
        producers[arm] = dict(role=pin['role'], sha256=pin['sha256'])
    bound = {}
    for arm in ARMS:
        for col in ('stage3_raw', 'stage3_proba'):
            a = arrays[f'{arm}.{col}']
            require(a['shape'] == [rows] and a['dtype'] == '<f8' and a['source'] == f'{arm}.{col}', f'{arm}.{col}')
            bound[f'{arm}.{col}'] = a['sha256']
    for arm in c['arms']:
        require(bound[f'{arm}.stage3_raw'] in c['training_alignment'], f'{arm}: contract names the bound raw digest')
        require(bound[f'{arm}.stage3_raw'] != bound[f'{arm}.stage3_proba'], f'{arm}: raw equals calibrated')
        mapped = [boundary['calibration']['arms'][arm][str(k)]['map_applied'] for k in range(5)]
        require(all(mapped), f'{arm}: a fold map was not applied (raw and calibrated would coincide)')
    for method in ('predict_proba_raw', 'predict_proba_calibrated'):
        require(callable(getattr(Stage3ServingModel, method, None)), 'Stage3ServingModel lacks ' + method)
    return dict(arms=list(c['arms']), producers=producers, bound=bound,
                serving_methods=['predict_proba_raw', 'predict_proba_calibrated'],
                mapped_folds={arm: 5 for arm in c['arms']}, level='records; no artifact or archive opened')


def targets(p, step2b):
    """T_k and R_ref per arm from the accepted Step 2B stage_value record (bound by reference)."""
    out = {}
    for arm in ARMS:
        a = step2b['stage_value']['arms'][arm]
        require(a['reference'] == p['arms'][arm]['reference'] and a['R_ref'] == p['arms'][arm]['R_ref'],
                f'{arm}: reference and R_ref')
        require(len(a['targets']) == 5 and all(t is not None and 0 < t <= 1 for t in a['targets']), f'{arm}: T_k')
        out[arm] = dict(reference=a['reference'], R_ref=a['R_ref'], T_k=a['targets'])
    return out


# --------------------------------------------------------------------------- evidence, register, verify
def check(parent_root=ROOT, pr45_root=PR45, path=REGISTRATION):
    """The fit-free Step 3A record body. Deterministic: the same files and records give the same digest."""
    p = registration(path)
    gov = governing(p)
    step2a, step2b, pr45 = parents(p, parent_root, pr45_root)
    boundary = step2a[V.BOUNDARY]
    summary = S.summary(STEP2B['run'], root=parent_root)
    tree = fit_tree(p)
    return dict(
        registration=dict(id=ID, version=VERSION, file='research_logs/pr46/predictive_arbitration_v1.json',
                          canonical_sha256=REGISTRATION_SHA256),
        governing=gov,
        parents=dict(step2a=dict(S.STEP2A), step2b=dict(STEP2B),
                     pr45={k: dict(run=v['run'], content_sha256=v['content_sha256'])
                           for k, v in p['parents']['pr45'].items()}),
        population=population(p, boundary, pr45['final_upstream_inputs']),
        eligibility=eligibility(p, summary),
        targets=targets(p, step2b),
        tree=tree,
        caps=dict(p['budget']['caps']),
        family=dict(m=p['family']['m'], slots=p['family']['slots']),
        chains=chains(p),
        constants=constants(p),
        raw_contract=raw_contract(p, boundary),
        fits=FITS,
        claim=CLAIM)


def register(root=ROOT, parent_root=ROOT, pr45_root=PR45):
    """One write-once c3_* run holding the record ``predictive_registration``, verified after writing."""
    body = check(parent_root, pr45_root)
    run = records.start_run(commit=3, seeds=dict(inner_folds=nested.INNER_SEED, bootstrap=S.SEED),
                            notebook=nested.NOTEBOOK, root=root, code_files=CODE)
    records.write_run_record(run, NAME, body)
    saved = verify(run.run_id, root, parent_root, pr45_root)
    return run.run_id, saved['content_sha256']


def verify(run_id, root=ROOT, parent_root=ROOT, pr45_root=PR45):
    """Recompute the record from the registration and its parents; the content digest must be identical."""
    saved = records.read_run_record(run_id, NAME, root=root)
    require(saved['run']['run_id'] == run_id and saved['run']['commit'] == 3, 'Not a Step 3A record')
    require(saved['content_sha256'] == records.content_digest(check(parent_root, pr45_root)),
            'Step 3A record differs from its registration or parents')
    return saved


def summarize(body):
    """Compact JSON summary of a record body for the console and the Windows wrapper."""
    return dict(registration=body['registration']['canonical_sha256'],
                parents=dict(step2a=body['parents']['step2a']['run'], step2b=body['parents']['step2b']['run']),
                population={k: body['population'][k] for k in ('train_rows', 'train_positives',
                                                               'stage_io_split_fingerprint')},
                eligibility={arm: dict(used=e['used'], stopped=e['stopped'], stage3_raw=e['stage3_raw'])
                             for arm, e in body['eligibility'].items()},
                fits={arm: body['tree'][arm]['total'] for arm in ARMS}, caps=body['caps'], family=body['family']['m'],
                chains={slot: len(steps) for slot, steps in body['chains']['chains'].items()},
                raw_contract=dict(arms=body['raw_contract']['arms'], bound=body['raw_contract']['bound']),
                targets={arm: t['T_k'] for arm, t in body['targets'].items()}, test_rows_read=0)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='authenticate everything and print JSON; write nothing')
    group.add_argument('--register', action='store_true', help='write one c3_* run with the Step 3A record')
    group.add_argument('--verify', metavar='RUN_ID', help='recompute a Step 3A record and compare its digest')
    group.add_argument('--tree', action='store_true', help='print the exact fit tree and accounting table')
    args = cli.parse_args(argv)
    if args.tree:
        p = registration()
        for row in accounting(p):
            print(json.dumps(row))
        return
    if args.register:
        run_id, digest = register()
        print(run_id, digest)
        body = check()
    elif args.verify:
        saved = verify(args.verify)
        print(args.verify, saved['content_sha256'])
        body = {k: v for k, v in saved.items() if k not in records.VOLATILE_KEYS}
    else:
        body = check()
    print(json.dumps(summarize(body), sort_keys=True))


if __name__ == '__main__':
    main()
