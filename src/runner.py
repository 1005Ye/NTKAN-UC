"""Structured raw commitment training. No repair or solver in the prediction path."""
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data import FeatureEncoder, load_data, digest, write_json
from development_data import load_development_data
from models import TeacherKAN
from structured_model import StructuredStudent
from uc_physics import PhysicsLoss, AdaptiveWeights
from repair import audit_commitment
from evaluation import binary_metrics, raw_probability_bce, export_predictions
from settings import PROJECT, BASE_PROJECT
from local_model import LocalResidualStudent
from objective import physical_objectives
from shortlist import shortlist_after
from power_labels import load_fit_power
from power_supervision import conditional_power_loss, add_power_loss


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(4)


def source_hashes():
    return {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')}


def audit_rows(data, indices, probability):
    raw = (probability >= .5).astype(np.int8)
    rows = []
    for i, u in zip(indices, raw):
        init = data.initial_for(i)
        result = audit_commitment(u, data.loads[i], data.params,
            reserve_margin=data.reserve, max_switches=1,
            initial_status=init['initial_status'], initial_up=init['initial_up_time'],
            initial_down=init['initial_down_time'], tolerance=1e-6)
        rows.append(dict(Day=int(data.days[i]), **result))
    return rows


@torch.no_grad()
def predict(model, x, data, indices, batch_size=32):
    model.eval()
    probability, dispatch = [], []
    for start in range(0, len(indices), batch_size):
        ix = indices[start:start + batch_size]
        logits, power = model(x[ix], data.initial_for(ix))
        probability.append(logits.sigmoid().reshape(-1, data.generators, 24).cpu().numpy())
        dispatch.append(power.sigmoid().reshape(-1, data.generators, 24).cpu().numpy())
    return np.concatenate(probability), np.concatenate(dispatch)


def metrics(data, indices, probability, rows):
    truth = data.states[indices]
    result = binary_metrics(truth, probability >= .5)
    result = {name: result[name] for name in ('Accuracy', 'Precision', 'Recall', 'F1')}
    result['BCE'] = raw_probability_bce(truth, probability)
    result['days'] = len(indices)
    result['raw_bad_days'] = sum(not r['CommitmentChecksPassed'] for r in rows)
    result['raw_violation_day_rate'] = result['raw_bad_days'] / len(indices)
    return result


def switch_targets(states, initial):
    """Only fitting labels are passed here. Last class is no transition."""
    previous = np.concatenate((initial['initial_status'][..., None], states[..., :-1]), axis=-1)
    changed = states != previous
    if np.any(changed.sum(-1) > 1):
        raise ValueError('Single-transition head requires <=1 transition in each training target')
    return np.where(changed.any(-1), changed.argmax(-1), states.shape[-1])


def teacher_checkpoint(system, seed):
    return PROJECT / 'models' / str(system) / 'teacher.pt'


def task_residual(logits, truth, teacher_logits):
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction='none')
    hard = (.5 * bce / logits.numel() + 1e-12).sqrt().flatten()
    kd = math.sqrt(.5 / logits.numel()) * (torch.sigmoid(logits / 2) - torch.sigmoid(teacher_logits / 2))
    return torch.cat((hard, kd.flatten()))


def train_one(system, seed, condition, run_tag, config):
    from capacity_training import hard_capacity_losses, FitCapacityFeedback
    assert condition in ('fixed', 'ntk_feedback')
    config = dict(config)
    destination = PROJECT / 'runs' / run_tag / system / f'seed_{seed}' / condition
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'summary.json').is_file():
        saved = json.loads((destination / 'run_manifest.json').read_text())
        if saved['config'] != config or saved['source_hashes'] != source_hashes():
            raise ValueError('Completed result has a different recipe/source; use a new RUN_TAG')
        print(f'Skipping completed {destination}', flush=True)
        return
    if any(destination.iterdir()):
        raise FileExistsError(f'Partial run exists; inspect it and choose a new RUN_TAG: {destination}')
    seed_all(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_development_data(BASE_PROJECT / 'datasets' / system / 'labels', system)
    fit = np.flatnonzero(data.days <= config['fit_end'])
    val = np.flatnonzero((data.days > config['fit_end']) & (data.days <= config['validation_end']))
    encoder = FeatureEncoder.fit([data], config['fit_end'], 'load')
    # Neither holdout features nor labels are transferred to the training device.
    x = torch.as_tensor(encoder.transform(data)[:config['validation_end']], device=device)
    y = torch.as_tensor(data.states[fit].reshape(len(fit), -1), dtype=torch.float32, device=device)
    loads = torch.as_tensor(data.loads[fit], dtype=torch.float32, device=device)
    target = torch.as_tensor(switch_targets(data.states[fit], data.initial_for(fit)), device=device)
    fit_power, power_source = load_fit_power(data, fit)
    power_target = torch.as_tensor(fit_power, dtype=torch.float32, device=device)
    del fit_power
    label_rows = audit_rows(data, fit, data.states[fit])
    if not all(row['CommitmentChecksPassed'] for row in label_rows):
        raise ValueError('Fitting labels fail the unchanged commitment audit')
    teacher_path = teacher_checkpoint(system, seed)
    checkpoint = torch.load(teacher_path, map_location=device, weights_only=True)
    if checkpoint['encoder'] != encoder.as_dict():
        raise ValueError('Frozen teacher encoder differs')
    if checkpoint['dataset_hashes'] != data.hashes:
        raise ValueError('Frozen teacher dataset differs')
    tc = checkpoint['config']
    if tc['train_end'] - tc['validation_days'] != config['fit_end']:
        raise ValueError('Frozen teacher fitting period differs')
    teacher = TeacherKAN([x.shape[1], tc['teacher_hidden'], tc['teacher_hidden'], data.generators * 24]).to(device)
    teacher.load_state_dict(checkpoint['model_state'])
    teacher.eval()
    with torch.no_grad():
        teacher_logits = torch.cat([teacher(x[fit[i:i+8]]) for i in range(0, len(fit), 8)])
    del teacher
    seed_all(seed + 1)
    model_class = LocalResidualStudent if config['architecture'] == 'local_residual' else StructuredStudent
    model = model_class(x.shape[1], config['hidden'], data.generators, 24, data.params).to(device)
    init_hash = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    seed_all(seed + 100)
    physics = PhysicsLoss({k: torch.as_tensor(v) for k, v in data.params.items()},
        reserve_margin=data.reserve, max_switches=1,
        initial_status=data.params['initial_status'], initial_power=data.params['initial_power'],
        initial_up_time=data.params['initial_up_time'], initial_down_time=data.params['initial_down_time']).to(device)
    balance = AdaptiveWeights(mode='fixed' if condition == 'fixed' else 'ntk_ema',
        update_every=config['ntk_update_every'], seed=seed, trace_ema=config['trace_ema'])
    feedback = FitCapacityFeedback(enabled=condition == 'ntk_feedback', fit_end=config['fit_end'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config['epochs'], eta_min=1e-5)
    pmax = torch.as_tensor(data.params['Pmax'], dtype=torch.float64, device=device)
    pmin = torch.as_tensor(data.params['Pmin'], dtype=torch.float64, device=device)
    manifest = dict(system=system, seed=seed, condition=condition, config=config,
        source_hashes=source_hashes(), dataset_hashes=data.hashes, encoder=encoder.as_dict(),
        teacher_path=str(teacher_path), teacher_sha256=digest(teacher_path),
        initial_model_sha256=init_hash, fit_days=data.days[fit].tolist(),
        validation_days=data.days[val].tolist(), holdout_values_parsed=False,
        raw_definition='direct structured-head sigmoid >= 0.5; no repair',
        selection='top3 lexicographic validation necessary bad days, BCE, epoch; later full raw dispatch selection', tolerance_mw=1e-6,
        ntk_scope='true smooth residuals only; STE outside NTK',
        power_supervision_source=power_source,
        power_supervision='label-U conditional power; online and adjustable mask; Pmax-normalized MSE',
        ntk_task_reference='unchanged original BCE+KD only; excludes power supervision',
        torch_version=str(torch.__version__), device=str(device))
    write_json(destination / 'run_manifest.json', manifest)
    pd.DataFrame(label_rows).to_csv(destination / 'fit_label_audit.csv', index=False)
    batch_size = config['batch_size']
    rng = np.random.default_rng(seed)
    top = []
    (destination / 'checkpoints').mkdir()
    logs, weight_rows = [], []
    order_hash = hashlib.sha256()
    started = time.perf_counter()
    for epoch in range(config['epochs']):
        if epoch % config['feedback_every'] == 0:
            fit_prob, _ = predict(model, x, data, fit)
            fit_rows = audit_rows(data, fit, fit_prob)
            feedback.update(data.days[fit], {
                'reserve_day_violations': torch.tensor([r['ReserveShortageHours'] > 0 for r in fit_rows]),
                'overgen_day_violations': torch.tensor([r['MinimumOvergenerationHours'] > 0 for r in fit_rows])})
        model.train()
        scale = max(0., min(1., (epoch - config['warmup'] + 1) / config['ramp']))
        order = rng.permutation(len(fit))
        order_hash.update(np.asarray([epoch,*order],dtype='<i8').tobytes())
        batches = list(np.array_split(order, max(1, math.ceil(len(order) / batch_size))))
        sums = dict(loss=0., task_loss=0., smooth_weighted=0., capacity_weighted=0., hard_reserve=0., hard_overgen=0., switch_ce=0., power_loss=0., power_weighted=0.)
        for local in batches:
            idx = fit[local]
            optimizer.zero_grad(set_to_none=True)
            details = model.forward_details(x[idx], data.initial_for(idx))
            logits, dispatch = details['logits'], details['dispatch']
            task = task_residual(logits, y[local], teacher_logits[local])
            probability = logits.sigmoid().reshape(-1, data.generators, 24)
            residuals = physics(probability, dispatch.sigmoid().reshape_as(probability),
                loads[local], initial=data.initial_for(idx)) if scale else {}
            weights = balance.compute(task, residuals, model.backbone.parameters()) if residuals else {}
            smooth = sum(weights[k] * r.square().sum() for k, r in residuals.items())
            cap, _ = hard_capacity_losses(probability, data.loads[idx], pmin, pmax,
                reserve=data.reserve, guard_ratio=config['guard_ratio'])
            ce = F.cross_entropy(details['switch_logits'].reshape(-1, 25), target[local].flatten())
            hard = feedback.gains['reserve'] * cap['reserve'] + feedback.gains['overgen'] * cap['overgen']
            task_loss = task.square().sum()
            smooth_weighted, capacity_weighted = physical_objectives(smooth, hard, config, scale)
            power_loss, _ = conditional_power_loss(dispatch.sigmoid().reshape_as(probability),
                y[local].reshape_as(probability), power_target[local], pmin, pmax)
            power_weighted = config['power_loss_weight'] * power_loss
            base_loss = task_loss + config['switch_ce_weight'] * ce + smooth_weighted + capacity_weighted
            loss = add_power_loss(base_loss, power_loss, config['power_loss_weight'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite objective, epoch {epoch+1}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            for key, value in dict(loss=loss, task_loss=task_loss, smooth_weighted=smooth_weighted,
                    capacity_weighted=capacity_weighted,hard_reserve=cap['reserve'], hard_overgen=cap['overgen'], switch_ce=ce,
                    power_loss=power_loss, power_weighted=power_weighted).items():
                sums[key] += float(value.detach() if torch.is_tensor(value) else value) * len(local) / len(fit)
            if residuals and (balance.step - 1) % config['ntk_update_every'] == 0:
                weight_rows.extend(dict(r, epoch=epoch + 1) for r in balance.last_records)
        scheduler.step()
        val_prob, _ = predict(model, x, data, val)
        rows = audit_rows(data, val, val_prob)
        m = metrics(data, val, val_prob, rows)
        row = dict(epoch=epoch+1, **sums, **m,
            last_fit_scan_bad_days=sum(not r['CommitmentChecksPassed'] for r in fit_rows),
            last_fit_scan_epoch=epoch-epoch%config['feedback_every']+1,
            reserve_gain=feedback.gains['reserve'], overgen_gain=feedback.gains['overgen'])
        logs.append(row)
        score = (int(m['raw_bad_days']), float(m['BCE']), epoch + 1)
        top, admitted, evicted = shortlist_after(top, score, 3)
        if admitted:
            checkpoint_path = destination / 'checkpoints' / f'epoch_{epoch+1:03d}.pt'
            torch.save(dict(model_state=model.state_dict(), config=config, epoch=epoch+1,
                encoder=encoder.as_dict(), system=system, seed=seed, condition=condition,
                source_hashes=manifest['source_hashes'], teacher_sha256=manifest['teacher_sha256'],
                dataset_hashes=data.hashes, validation=m), checkpoint_path)
            if evicted is not None:
                (destination / 'checkpoints' / f'epoch_{evicted[2]:03d}.pt').unlink()
            write_json(destination / 'screening_progress.json', dict(top3=top, latest_epoch=epoch+1))
        pd.DataFrame([row]).to_csv(destination / 'training.csv', mode='a', header=epoch==0, index=False)
        if epoch % 10 == 0 or epoch + 1 == config['epochs']:
            print(f'{system} {condition} epoch {epoch+1}/{config["epochs"]}: val {m["raw_bad_days"]}/{len(val)} bad; BCE={m["BCE"]:.5f}; shortlist_best={top[0]}', flush=True)
    pd.DataFrame(weight_rows).to_csv(destination / 'ntk_trace_weights.csv', index=False)
    write_json(destination / 'pairing_provenance.json', dict(initial_model_sha256=init_hash,
        teacher_sha256=manifest['teacher_sha256'], data_order_sha256=order_hash.hexdigest(),
        completed_epochs=config['epochs'], selection=manifest['selection']))
    records = []
    for rank, score in enumerate(top, 1):
        epoch = score[2]
        checkpoint_path = destination / 'checkpoints' / f'epoch_{epoch:03d}.pt'
        selected = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(selected['model_state'])
        prob, alpha = predict(model, x, data, val)
        rows = audit_rows(data, val, prob)
        result = metrics(data, val, prob, rows)
        assert int(result['raw_bad_days']) == score[0]
        assert abs(result['BCE'] - score[1]) < 1e-12
        folder = destination / 'candidates' / f'epoch_{epoch:03d}'
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(folder / 'raw_audit_by_day.csv', index=False)
        export_predictions(prob, data.days[val], folder / 'predictions/probabilities.csv')
        export_predictions((prob >= .5).astype(np.int8), data.days[val], folder / 'predictions/raw.csv')
        export_predictions(alpha, data.days[val], folder / 'predictions/dispatch_fraction.csv')
        record = dict(System=system, Seed=seed, Condition=condition, CapacityScale=config['capacity_scale'],
            PowerLossWeight=config['power_loss_weight'],
            Architecture=config['architecture'], ScreeningRank=rank, Epoch=epoch, Metrics=result,
            RunPath=str(destination), CheckpointPath=str(checkpoint_path), CheckpointSHA256=digest(checkpoint_path),
            CandidatePath=str(folder), ManifestSHA256=digest(destination / 'run_manifest.json'),
            ProbabilityPath=str(folder / 'predictions/probabilities.csv'),
            ProbabilitySHA256=digest(folder / 'predictions/probabilities.csv'),
            RawPath=str(folder / 'predictions/raw.csv'), RawSHA256=digest(folder / 'predictions/raw.csv'),
            AlphaPath=str(folder / 'predictions/dispatch_fraction.csv'), AlphaSHA256=digest(folder / 'predictions/dispatch_fraction.csv'),
            AlphaDtype='float32',
            ProbabilityDtype='float32', EvaluatedDays=data.days[val].tolist(),
            FullRawDispatchEvaluated=False, IsFinalSelectedModel=False)
        write_json(folder / 'summary.json', record)
        records.append(record)
    assert len(records) == 3
    write_json(destination / 'shortlist_locked.json', dict(records=records, source_hashes=manifest['source_hashes'],
        selection=manifest['selection'], holdout_used=False, no_pruning=True))
    result = dict(system=system, seed=seed, condition=condition, completed_epochs=config['epochs'],
        shortlist_count=3, stage='screening_shortlist_not_full_dispatch_selection', holdout_used=False,
        screening_best=records[0]['Metrics'], training_seconds=time.perf_counter()-started)
    write_json(destination / 'summary.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result
