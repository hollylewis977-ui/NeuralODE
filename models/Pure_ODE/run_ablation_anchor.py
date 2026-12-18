"""Slurm pilot: event-time h64 anchor plus dynamic h64 increment."""
import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def detach_state(state):
    return dataclasses.replace(state, **{item.name: getattr(state, item.name).detach()
        for item in dataclasses.fields(state) if torch.is_tensor(getattr(state, item.name))})


def maxabs(value):
    return float(value.detach().abs().max())


class AnchorDeltaAdapter(torch.nn.Module):
    """Read the fixed event anchor and dynamic increment separately."""

    def __init__(self, anchor_h, memory_dim=24):
        super().__init__()
        self.register_buffer('anchor_h', anchor_h.detach().clone(), persistent=False)
        width = anchor_h.shape[-1]
        self.net = torch.nn.Sequential(torch.nn.Linear(2 + 2*width + memory_dim + 2 + 4, 64),
            torch.nn.SiLU(), torch.nn.Linear(64,64), torch.nn.SiLU(), torch.nn.Linear(64,width))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, field, effective_h, lifted_H, positions, controls):
        delta_h = effective_h - self.anchor_h
        values = torch.cat((field, self.anchor_h, delta_h, lifted_H, positions, controls), dim=-1)
        return .05 * self.net(values).tanh()


def context(args, reference=False):
    sys.path.insert(0, str(args.frozen_code))
    from configs.data_loader import NpzBatch, normalize_coords, reference_graph
    from models.trainer import load_checkpoint
    control = load_module('anchor_ablation_control', Path(__file__).with_name('controlled_ablation.py'))
    model, scaler, _ = load_checkpoint(args.checkpoint, args.device)
    model.eval().requires_grad_(False)
    if reference:
        raw = np.load(args.reference / 'coords.npy')
        history_values = np.array(np.load(args.reference / 'prefix.npy', mmap_mode='r')[:251], copy=True)
    else:
        batch = NpzBatch(args.data_dir / 'batch_000.npz')
        raw = np.array(batch.array('x_uni')[0], copy=True)
        history_values = batch.fields(0, 0, 251)
        batch.close()
    coords = torch.from_numpy(normalize_coords(raw)).to(args.device)
    graph = reference_graph(raw, 7, args.device)
    history = torch.from_numpy(scaler.encode(history_values)[None]).to(args.device)
    with torch.no_grad():
        state = model.initial_state(history)
        pre = [scaler.decode(model.field(state)[0].cpu().numpy())]
        for _ in range(100):
            state = model.advance(state, coords, graph, 2.)
            pre.append(scaler.decode(model.field(state)[0].cpu().numpy()))
    return control, model, scaler, raw, coords, graph, state, np.stack(pre)


def maskspec(name):
    if name == 'none':
        return {'kind': 'empty'}
    return {'kind': 'annulus', 'center': [40., 40.], 'radius_mm': 12.,
            'width_mm': 2.5, 'gap_degrees': 20. if name == 'gap20deg_ring' else 0., 'gap_center_degrees': 0.}


def controlled(control, model, raw, graph, coords, name, adapter=None):
    wrapper = control.prepare_control(model, raw, graph, maskspec(name), normalized_coords=coords)
    wrapper.adapter = adapter
    return wrapper


def audit(args):
    started = time.perf_counter()
    control, model, scaler, raw, coords, graph, state, pre = context(args)
    rows = []
    with torch.no_grad():
        for name in ('none', 'closed_ring', 'gap20deg_ring'):
            wrapper = controlled(control, model, raw, graph, coords, name)
            dynamic = wrapper.rebase(state, mode='old_h_dynamic')
            anchored = wrapper.rebase(state, mode='fixed64_delta64')
            frozen = wrapper.rebase(state, mode='h_frozen')
            base = anchored.base_h.clone()
            for duration in (2., 18.):
                dynamic = wrapper.advance(dynamic, duration)
                anchored = wrapper.advance(anchored, duration)
                frozen = wrapper.advance(frozen, duration)
            alive = wrapper.active_mask
            row = {'variant': name, 'active_nodes': int(alive.sum()),
                   'regions': wrapper.base_model.region_count,
                   'field_dynamic_vs_anchor_max': maxabs(dynamic.field[:, alive] - anchored.field[:, alive]),
                   'h_dynamic_vs_anchor_max': maxabs(wrapper.effective_h(dynamic)[:, alive] - wrapper.effective_h(anchored)[:, alive]),
                   'base_h_change': maxabs(anchored.base_h - base),
                   'delta_h_max': maxabs(anchored.h[:, alive]),
                   'frozen_vs_dynamic_field_max': maxabs(frozen.field[:, alive] - dynamic.field[:, alive]),
                   'all_finite': bool(torch.isfinite(anchored.field).all())}
            event = wrapper.rebase(state, mode='fixed64_delta64')
            row['event_field_jump'] = maxabs(event.field[:,alive] - model.field(state)[:,alive])
            row['event_h_jump'] = maxabs(wrapper.effective_h(event)[:,alive] - state[:,:model.node_count,2:][:,alive])
            if model.memory_mode != 'none':
                row['event_H_lift_jump'] = maxabs(event.memory[:,wrapper.region_index[alive]] -
                    model.global_state(state)[:,model.region_index[alive]])
            rate = wrapper.rhs(event)
            repeated = wrapper.rhs(event)
            row['repeated_field_rhs_max_difference'] = maxabs(repeated.field[:,alive]-rate.field[:,alive])
            row['repeated_H_rhs_max_difference'] = maxabs(repeated.memory-rate.memory)
            perturbed = detach_state(event)
            perturbed.field = event.field.clone()
            perturbed.h = event.h.clone()
            perturbed.field[:,~alive] += .125
            perturbed.h[:,~alive] += .5
            changed = wrapper.rhs(perturbed)
            row['lesion_perturbation_live_field_rhs_change'] = maxabs(changed.field[:,alive]-rate.field[:,alive])
            row['lesion_perturbation_H_rhs_change'] = maxabs(changed.memory-rate.memory)
            if name == 'closed_ring':
                radius = np.linalg.norm(raw-np.array([40.,40.]),axis=1)
                inside = torch.as_tensor(radius<10.75, device=args.device) & alive
                outside = torch.as_tensor(radius>13.25, device=args.device) & alive
                perturbed = detach_state(event)
                perturbed.field = event.field.clone()
                perturbed.h = event.h.clone()
                perturbed.memory = event.memory.clone()
                perturbed.field[:,inside,0] += 1./150.
                perturbed.h[:,inside] += .01
                perturbed.memory[:,torch.unique(wrapper.region_index[inside])] += .01
                changed = wrapper.rhs(perturbed)
                row['inside_perturbation_outside_field_rhs_change'] = maxabs(changed.field[:,outside]-rate.field[:,outside])
            if name == 'none':
                original = model.advance(state.clone(), coords, graph, 20.)
                row['empty_vs_original_field_max'] = maxabs(model.field(original) - anchored.field)
            rows.append(row)
    checks = {'dynamic_anchor_field_within_1e_4': all(r['field_dynamic_vs_anchor_max'] <= 1e-4 for r in rows),
              'dynamic_anchor_h_within_1e_3': all(r['h_dynamic_vs_anchor_max'] <= 1e-3 for r in rows),
              'baseline_h_fixed_exactly': all(r['base_h_change'] == 0 for r in rows),
              'dynamic_delta_not_zero': all(r['delta_h_max'] > 0 for r in rows),
              'all_finite': all(r['all_finite'] for r in rows),
              'empty_recovers_original': rows[0]['empty_vs_original_field_max'] <= 1e-4,
              'event_continuous': all(r['event_field_jump']==0 and r['event_h_jump']==0 and r.get('event_H_lift_jump',0)==0 for r in rows),
              'lesion_inputs_excluded': all(r['lesion_perturbation_live_field_rhs_change']<=max(10*r['repeated_field_rhs_max_difference'],1e-8)
                  and r['lesion_perturbation_H_rhs_change']<=max(10*r['repeated_H_rhs_max_difference'],1e-8) for r in rows),
              'closed_ring_rhs_isolated': rows[1]['inside_perturbation_outside_field_rhs_change']<=max(10*rows[1]['repeated_field_rhs_max_difference'],1e-8)}
    save_json(args.run_dir / 'audit.json', {'job_id': os.environ['SLURM_JOB_ID'], 'seconds': time.perf_counter()-started,
              'input': 'existing train batch000/s00 true0–500ms; autonomous500–700ms', 'rows': rows, 'checks': checks})
    print(json.dumps({'audit_checks': checks, 'rows': rows}), flush=True)
    return 0 if all(checks.values()) else 1


def rollout(wrapper, state, scaler, steps=150):
    values = []
    with torch.no_grad():
        for _ in range(steps):
            state = wrapper.advance(state, 2.)
            values.append(scaler.decode(state.field[0].cpu().numpy()))
    return np.stack(values), state


def reference_fields(args, name):
    prefix = np.load(args.reference / 'prefix.npy', mmap_mode='r')
    suffix = np.load(args.reference / f'{name}.npy', mmap_mode='r')
    return np.concatenate((prefix[250:351], suffix[1:151]), axis=0)


@torch.inference_mode()
def forecast(args):
    """Forecast from a directory containing coordinates and the observed V/Ca prefix."""
    control, model, scaler, raw, coords, graph, event, pre = context(args, reference=True)
    if args.event_checkpoint is not None:
        from models.trainer import load_checkpoint
        event_model, event_scaler, _ = load_checkpoint(args.event_checkpoint, args.device)
        if event_scaler.state_dict() != scaler.state_dict():
            raise ValueError('The two checkpoints use different V/Ca scales')
        for name in ('node_count', 'width', 'memory_mode', 'memory_dim', 'region_count'):
            if getattr(model, name) != getattr(event_model, name):
                raise ValueError(f'The two checkpoints use different {name} values')
        if model.memory_mode != 'none' and not torch.equal(model.region_index, event_model.region_index):
            raise ValueError('The two checkpoints assign nodes to different parent regions')
        model = event_model
    wrapper = controlled(control, model, raw, graph, coords, args.branch)
    boundary_messages = getattr(args, 'boundary_messages', 'cut')
    if boundary_messages != 'cut':
        wrapper.conserve_neighbor_mass(graph, boundary_messages)
    state = wrapper.rebase(event)
    pending = args.run_dir / f'prediction-{os.getpid()}.tmp.npy'
    values = np.lib.format.open_memmap(pending, mode='w+',
        dtype=np.float32, shape=(args.forecast_steps, model.node_count, 2))
    before = min(args.forecast_steps, len(pre) - 1)
    values[:before] = pre[1:before + 1]
    for index in range(before, args.forecast_steps):
        state = wrapper.advance(state, 2.)
        values[index] = scaler.decode(state.field[0].cpu().numpy())
    values.flush()
    del values
    pending.replace(args.run_dir / 'prediction.npy')
    save_json(args.run_dir / 'forecast.json', {
        'job': os.environ['SLURM_JOB_ID'], 'branch': args.branch, 'event_ms': 700,
        'input_ms': [0, 500], 'first_ms': 502, 'last_ms': 500 + 2 * args.forecast_steps,
        'step_between_outputs_ms': 2, 'units': ['mV', 'mM'], 'adapter': None,
        'boundary_messages': boundary_messages,
        'checkpoint': str(args.checkpoint), 'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        'event_checkpoint': str(args.event_checkpoint) if args.event_checkpoint else None,
        'event_checkpoint_sha256': hashlib.sha256(args.event_checkpoint.read_bytes()).hexdigest() if args.event_checkpoint else None})
    return 0


def fit(args):
    started = time.perf_counter()
    control, model, scaler, raw, coords, graph, state700, pre = context(args, reference=True)
    adapter = AnchorDeltaAdapter(state700[:,:model.node_count,2:], memory_dim=model.memory_dim).to(args.device)
    wrappers = {name: controlled(control, model, raw, graph, coords, name)
                for name in ('none', 'closed_ring', 'gap20deg_ring')}
    ai_edges=graph.coalesce().indices().cpu().numpy()
    crn_edges=np.load(args.reference/'graph.npz')['edge_index']
    ai_keys=ai_edges[0]*len(raw)+ai_edges[1]
    crn_keys=crn_edges[0]*len(raw)+crn_edges[1]
    graph_comparison={'AI_directed_edges':len(ai_keys),'CRN_directed_edges':len(crn_keys),
        'AI_only_edges':len(np.setdiff1d(ai_keys,crn_keys)), 'CRN_only_edges':len(np.setdiff1d(crn_keys,ai_keys))}
    mask_matches={name:bool(np.array_equal(wrapper.active_mask.cpu().numpy(),np.load(args.reference/f'alive_{name}.npy')))
        for name,wrapper in wrappers.items() if name!='none'}
    baseline = {}
    for name, wrapper in wrappers.items():
        suffix, _ = rollout(wrapper, wrapper.rebase(state700, mode='fixed64_delta64'), scaler)
        baseline[name] = np.concatenate((pre, suffix))
        np.save(args.run_dir / f'pred_initial_{name}.npy', baseline[name])
    optimizer = torch.optim.Adam(adapter.parameters(), lr=args.learning_rate)
    training_rows = []
    targets = {name: torch.from_numpy(scaler.encode(np.array(
        np.load(args.reference / f'{name}.npy', mmap_mode='r')[1:151], copy=True))).to(args.device)
        for name in ('closed_ring', 'gap20deg_ring')}
    none_target = torch.from_numpy(scaler.encode(np.array(
        np.load(args.reference/'none.npy',mmap_mode='r')[1:151],copy=True))).to(args.device)
    none_prediction = torch.from_numpy(scaler.encode(baseline['none'][101:])).to(args.device)
    updates = 0
    for epoch in range(args.epochs):
        for name in ('closed_ring', 'gap20deg_ring'):
            wrapper = wrappers[name]
            wrapper.adapter = adapter
            state = wrapper.rebase(state700, mode='fixed64_delta64')
            alive = wrapper.active_mask
            epoch_loss = 0.
            for start in range(0, 150, 5):
                optimizer.zero_grad(set_to_none=True)
                predictions = []
                for offset in range(start, start + 5):
                    state = wrapper.advance(state, 2.)
                    predictions.append(state.field[0])
                prediction = torch.stack(predictions)[:, alive]
                truth = targets[name][start:start+5, alive]
                error = (prediction - truth).square()
                paired_error = ((prediction-none_prediction[start:start+5,alive]) -
                                (truth-none_target[start:start+5,alive])).square()
                activity = (truth[..., 0] > (80./150.)).to(truth.dtype)
                loss = error.mean() + paired_error.mean() + .25 * (error.mean(-1) * activity).sum() / activity.sum().clamp_min(1.)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
                finite = bool(torch.isfinite(gradient_norm))
                if not finite:
                    save_json(args.run_dir / 'training_failure.json', {'epoch': epoch+1, 'variant': name,
                        'step': start, 'updates': updates, 'gradient_norm': float(gradient_norm)})
                    return 1
                optimizer.step()
                updates += 1
                epoch_loss += float(loss.detach())
                state = detach_state(state)
            row = {'epoch': epoch+1, 'variant': name, 'mean_chunk_loss': epoch_loss/30, 'updates': updates}
            training_rows.append(row)
            save_json(args.run_dir / 'training_progress.json', {'rows': training_rows, 'status': 'training'})
            print(json.dumps(row), flush=True)
    checkpoint = {'adapter': adapter.state_dict(), 'optimizer': optimizer.state_dict(),
                  'epochs': args.epochs, 'updates': updates, 'parent': str(args.checkpoint)}
    torch.save(checkpoint, args.run_dir / 'adapter_final.pt')
    restored = AnchorDeltaAdapter(state700[:,:model.node_count,2:], memory_dim=model.memory_dim).to(args.device)
    restored.load_state_dict(torch.load(args.run_dir / 'adapter_final.pt', map_location=args.device, weights_only=False)['adapter'])
    reload_equal = all(torch.equal(a, b) for a, b in zip(adapter.state_dict().values(), restored.state_dict().values()))
    probe_wrapper=wrappers['closed_ring']
    with torch.no_grad():
        probe_wrapper.adapter=adapter
        before=probe_wrapper.advance(probe_wrapper.rebase(state700),20.)
        probe_wrapper.adapter=restored
        after=probe_wrapper.advance(probe_wrapper.rebase(state700),20.)
        reload_prediction_difference=maxabs(before.field-after.field)
    for name, wrapper in wrappers.items():
        wrapper.adapter = restored
        suffix, final = rollout(wrapper, wrapper.rebase(state700, mode='fixed64_delta64'), scaler)
        np.save(args.run_dir / f'pred_final_{name}.npy', np.concatenate((pre, suffix)))
        if name == 'none':
            empty_diff = float(np.max(np.abs(np.concatenate((pre, suffix)) - baseline[name])))
        # Continuation is a capability check; no truth beyond1000ms is scored here.
        _, continued = rollout(wrapper, final, scaler, steps=10)
        save_json(args.run_dir / f'continuation_{name}.json', {'end_ms': 1020,
                  'finite': bool(torch.isfinite(continued.field).all()), 'accuracy_assessed_after1000': False})
    save_json(args.run_dir / 'fit_report.json', {'status': 'completed', 'job_id': os.environ['SLURM_JOB_ID'],
        'seconds': time.perf_counter()-started, 'train_cases': [['batch_000.npz', 0]], 'validation_cases': 0,
        'test_cases': 0, 'epochs': args.epochs, 'updates': updates, 'adapter_parameters': sum(p.numel() for p in adapter.parameters()),
        'parent_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(), 'normalization': scaler.state_dict(),
        'old_backbone_trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
        'AI_vs_CRN_graph':graph_comparison,'AI_vs_reference_alive_mask_equal':mask_matches,
        'observed_ms': [0,500], 'event_ms': 700, 'supervision_ms': [702,1000],
        'training': 'fixed final epoch; hidden residual reads anchor64 and delta64 separately;10ms truncated gradients; state+paired_response+activity loss; no truth state resets',
        'adapter_reloaded_tensor_equal': reload_equal, 'empty_control_max_physical_change': empty_diff,
        'adapter_reload_20ms_prediction_normalized_max_difference':reload_prediction_difference,
        'scope': 'single training case fitting experiment; not generalization, formal750, or clinical efficacy'})
    return 0


def render(args):
    sys.path.insert(0, str(args.frozen_code))
    from configs.metrics import crossing_metrics
    renderer = load_module('anchor_existing_renderer', args.renderer)
    raw = np.load(args.reference / 'coords.npy')
    times = np.arange(500, 1001, 2)
    args.figures.mkdir(exist_ok=True, parents=True)
    records = []
    event_rows = []
    common_alive = np.load(args.reference / 'alive_closed_ring.npy') & np.load(args.reference / 'alive_gap20deg_ring.npy')
    limits = {'V':[float('inf'),float('-inf')], 'Ca':[float('inf'),float('-inf')]}
    errors = {'V':0.,'Ca':0.}
    response_limits={'V':[1e-9,1e-9], 'Ca':[1e-9,1e-9]}
    for stage in ('initial','final'):
        control_truth=reference_fields(args,'none')
        control_pred=np.load(args.run_dir/f'pred_{stage}_none.npy',mmap_mode='r')
        for name in ('none','closed_ring','gap20deg_ring'):
            truth=reference_fields(args,name)
            prediction=np.load(args.run_dir/f'pred_{stage}_{name}.npy',mmap_mode='r')
            alive=np.ones(len(raw),bool) if name=='none' else np.load(args.reference/f'alive_{name}.npy')
            for channel,field,scale,denominator in ((0,'V',1.,150.),(1,'Ca',1e6,.0012)):
                values=(truth[:,alive,channel],prediction[:,alive,channel])
                limits[field][0]=min(limits[field][0],*(float(v.min()*scale) for v in values))
                limits[field][1]=max(limits[field][1],*(float(v.max()*scale) for v in values))
                errors[field]=max(errors[field],float(np.max(np.abs(values[1]-values[0]))/denominator*100))
                if name!='none':
                    true_delta=(truth[:,common_alive,channel]-control_truth[:,common_alive,channel])*scale
                    pred_delta=(prediction[:,common_alive,channel]-control_pred[:,common_alive,channel])*scale
                    response_limits[field][0]=max(response_limits[field][0],float(np.max(np.abs(true_delta))),float(np.max(np.abs(pred_delta))))
                    response_limits[field][1]=max(response_limits[field][1],float(np.max(np.abs(pred_delta-true_delta))))
    for stage in ('initial', 'final'):
        none_pred = np.load(args.run_dir / f'pred_{stage}_none.npy', mmap_mode='r')
        none_true = reference_fields(args, 'none')
        for name in ('none', 'closed_ring', 'gap20deg_ring'):
            truth = reference_fields(args, name)
            prediction = np.load(args.run_dir / f'pred_{stage}_{name}.npy', mmap_mode='r')
            alive = np.ones(len(raw), bool) if name == 'none' else np.load(args.reference / f'alive_{name}.npy')
            for lo, hi in ((502,700), (702,1000), (502,1000)):
                selected = (times >= lo) & (times <= hi)
                error = (prediction[selected][:,alive].astype(np.float64) - truth[selected][:,alive]) / np.array([150., .0012])
                scores = np.sqrt(np.mean(error**2, axis=(0,1))) * 100
                records.append({'stage': stage, 'variant': name, 'start_ms': lo, 'end_ms': hi,
                    'nodes': int(alive.sum()), 'frames': int(selected.sum()), 'V_nrmse_percent': float(scores[0]), 'Ca_nrmse_percent': float(scores[1])})
            tail_true = truth[100:,alive,0]
            tail_pred = prediction[100:,alive,0]
            event = crossing_metrics((tail_true[:-1]<-20)&(tail_true[1:]>=-20),
                                     (tail_pred[:-1]<-20)&(tail_pred[1:]>=-20))
            event_rows.append({'stage':stage,'variant':name,**event})
            save_json(args.run_dir / f'events_{stage}_{name}.json', event)
            if stage == 'final' or name != 'none':
                out = args.figures / f'{stage}_{name}'
                out.mkdir(exist_ok=True)
                # Keep raw forecasts in the server run; the existing renderer receives only surviving nodes.
                npz = args.run_dir / f'plot_{stage}_{name}.npz'
                points,_=renderer.select_three_points({'x':raw[alive,0],'y':raw[alive,1]})
                original_points=np.flatnonzero(alive)[points]
                observed=np.load(args.reference/'prefix.npy',mmap_mode='r')[:250,original_points]
                display_extra={} if name=='none' else {'display_before_ms':700.,'display_extra_coords':raw[~alive],
                    'display_extra_true_v':truth[:,~alive,0],'display_extra_pred_v':prediction[:,~alive,0],
                    'display_extra_true_ca':truth[:,~alive,1],'display_extra_pred_ca':prediction[:,~alive,1]}
                np.savez(npz, coords=raw[alive], times_ms=times,
                    true_v=truth[:,alive,0], pred_v=prediction[:,alive,0],
                    true_ca=truth[:,alive,1], pred_ca=prediction[:,alive,1],
                    history_times_ms=np.arange(0,500,2),history_v_points=observed[...,0],history_ca_points=observed[...,1],**display_extra)
                renderer.render(npz, out, f'h64 anchor + delta64 | {stage} | {name} | train fit | event700ms', core_only=True,
                    field_limits=limits, error_limits=errors)
                (out / 'metadata.json').unlink()
                npz.unlink()
            if name != 'none':
                selected = times > 700
                delta_pred = prediction[selected][:,common_alive] - none_pred[selected][:,common_alive]
                delta_true = truth[selected][:,common_alive] - none_true[selected][:,common_alive]
                diff = (delta_pred.astype(np.float64)-delta_true) / np.array([150.,.0012])
                scores = np.sqrt(np.mean(diff**2,axis=(0,1)))*100
                records.append({'stage':stage, 'variant':name+'_paired_response', 'start_ms':702,'end_ms':1000,
                    'nodes':int(common_alive.sum()),'frames':150,'V_nrmse_percent':float(scores[0]),'Ca_nrmse_percent':float(scores[1])})
                all_true_delta=truth[:,common_alive]-none_true[:,common_alive]
                all_pred_delta=prediction[:,common_alive]-none_pred[:,common_alive]
                renderer.plot_paired_response(raw[common_alive],times,all_true_delta,all_pred_delta,
                    args.figures/f'{stage}_{name}',f'{stage} | {name} | single training case fit',response_limits=response_limits)
                magnitude=np.sqrt(np.mean((all_true_delta[101:].astype(np.float64)/np.array([150.,.0012]))**2,axis=(0,1)))*100
                save_json(args.run_dir/f'true_response_{name}.json',{'V_response_rms_percent':float(magnitude[0]),
                    'Ca_response_rms_percent':float(magnitude[1]),'common_surviving_nodes':int(common_alive.sum())})
    import csv
    with (args.figures / 'window_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    with (args.figures/'activation_metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(event_rows[0])); writer.writeheader(); writer.writerows(event_rows)
    fit_report=json.loads((args.run_dir/'fit_report.json').read_text())
    save_json(args.run_dir/'render_report.json', {'status':'completed','job_id':os.environ['SLURM_JOB_ID'],
        'figures':str(args.figures),'metric_rows':len(records),'fit_report':fit_report,
        'limitation':'single train case; futureGT used in fitting; not heldout performance'})
    print(json.dumps({'render_completed':True,'metrics':records}),flush=True)
    return 0


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        print('Project execution requires server254 Slurm', file=sys.stderr)
        return 1
    parser=argparse.ArgumentParser(description=__doc__)
    root=Path('/data1/mhl/PDE 心脏代码2')
    parser.add_argument('--phase',choices=['audit','fit','render','forecast'],required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--figures',type=Path)
    parser.add_argument('--data-dir',type=Path,default=root/'dataset')
    parser.add_argument('--frozen-code',type=Path,default=root/'archive/millisecond_distillation_cvode_20261104/session_018/source/project')
    parser.add_argument('--checkpoint',type=Path,default=root/'archive/free_window_finetune_20261104/session_001/selected_candidate.pt')
    parser.add_argument('--renderer',type=Path,default=root/'NeuralODE/visualizetions/generate_visualizations.py')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--epochs',type=int,default=3)
    parser.add_argument('--learning-rate',type=float,default=1e-3)
    parser.add_argument('--branch',choices=['none','closed_ring','gap20deg_ring'],default='closed_ring')
    parser.add_argument('--event-checkpoint',type=Path,help='Optional same-architecture weights applied at 700 ms to the carried state')
    parser.add_argument('--forecast-steps',type=int,default=750)
    parser.add_argument('--boundary-messages', choices=('cut', 'reflect', 'rescale'), default='cut',
                        help='Forecast only. Drop cut-edge weights, return them to their node, or redistribute over surviving neighbors.')
    args=parser.parse_args()
    if args.phase != 'forecast' and args.boundary_messages != 'cut':
        parser.error('--boundary-messages applies to forecast')
    args.reference=args.reference or args.run_dir/'reference'
    args.figures=args.figures or args.run_dir/'figures'
    args.run_dir.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(20261114); np.random.seed(20261114)
    torch.set_num_threads(4); torch.set_float32_matmul_precision('highest')
    return {'audit':audit,'fit':fit,'render':render,'forecast':forecast}[args.phase](args)


if __name__=='__main__':
    sys.exit(main())
