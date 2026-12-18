#!/usr/bin/env python3
# 画图：读一个病例的预测 NPZ，画 V/Ca 场图、三点时间曲线和误差分布。
"""
V/Ca 预测结果综合可视化脚本 (SCI论文风格)
生成误差分布图和时序对比图
"""

import argparse
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================== SCI论文风格全局配置 ====================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 20
plt.rcParams['axes.labelsize'] = 22
plt.rcParams['axes.titlesize'] = 24
plt.rcParams['xtick.labelsize'] = 20
plt.rcParams['ytick.labelsize'] = 20
plt.rcParams['legend.fontsize'] = 18
plt.rcParams['figure.titlesize'] = 26
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['savefig.facecolor'] = 'white'
plt.rcParams['savefig.dpi'] = 150
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['axes.grid'] = False
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.top'] = True
plt.rcParams['ytick.right'] = True

# SCI论文配色方案
SCI_COLORS = {
    'true': '#000000',
    'pred': '#1f77b4',
    'pred2': '#ff7f0e',
    'pred3': '#2ca02c',
    'v_cmap': 'viridis',
    'ca_cmap': 'viridis',
    'error_cmap': 'magma'  # 沿用 AR calcium.pdf 的非负绝对误差配色
}


NRMSE_DENOMINATORS = {"V": 150.0, "Ca": 0.0012}


def load_npz_data(path, model_name):
    """加载项目 rollout NPZ：times_ms、coords、true_v、pred_v、true_ca(mM)、pred_ca(mM)"""
    with np.load(path, allow_pickle=False) as archive:
        coords = np.asarray(archive["coords"], dtype=np.float64)
        fields = {key: np.asarray(archive[key], dtype=np.float64)
                  for key in ("true_v", "pred_v", "true_ca", "pred_ca")}
        times_ms = np.asarray(archive["times_ms"], dtype=np.float64)
        pre_event_display = None
        if 'display_before_ms' in archive:
            pre_event_display = {'end_ms':float(archive['display_before_ms']),
                'coords':np.asarray(archive['display_extra_coords'])}
            for name in ('true_v','pred_v','true_ca','pred_ca'):
                pre_event_display[name]=np.asarray(archive[f'display_extra_{name}'])
    forecast_indices = np.flatnonzero(times_ms > 500)
    return {
        'x': coords[:, 0],
        'y': coords[:, 1],
        'true_V': fields["true_v"],
        'pred_V': fields["pred_v"],
        'true_Ca': fields["true_ca"],
        'pred_Ca': fields["pred_ca"],
        'times_ms': times_ms,
        'model': model_name,
        'metadata': {'source': str(path)},
        'forecast_start_index': int(forecast_indices[0]),
        'pre_event_display': pre_event_display,
    }


def calculate_fixed_nrmse(data, start_index=None):
    """按项目固定分母（V 150 mV、Ca 0.0012 mM）计算预测区间 NRMSE，与台账口径一致。"""
    if start_index is None:
        start_index = data.get('forecast_start_index', 1)
    rmse_V = np.sqrt(np.mean((data['pred_V'][start_index:] - data['true_V'][start_index:]) ** 2))
    rmse_Ca = np.sqrt(np.mean((data['pred_Ca'][start_index:] - data['true_Ca'][start_index:]) ** 2))
    return rmse_V / NRMSE_DENOMINATORS["V"] * 100, rmse_Ca / NRMSE_DENOMINATORS["Ca"] * 100


def left_normalize(data, fixed=False):
    """左归一化：归一化到 [0, 1] 范围"""
    normalized = {
        'x': data['x'],
        'y': data['y'],
        'true_V': data['true_V'],
        'pred_V': data['pred_V'],
        'true_Ca': data['true_Ca'],
        'pred_Ca': data['pred_Ca'],
        'times_ms': data['times_ms'],
        'model': data['model'],
        'fixed_normalization': fixed,
        'forecast_start_index': data.get('forecast_start_index', 1),
        'pre_event_display': data.get('pre_event_display'),
        'true_V_min': np.min(data['true_V']),
        'true_V_max': np.max(data['true_V']),
        'true_Ca_min': np.min(data['true_Ca']),
        'true_Ca_max': np.max(data['true_Ca']),
    }

    v_range = normalized['true_V_max'] - normalized['true_V_min'] + 1e-8
    normalized['true_V_norm'] = (data['true_V'] - normalized['true_V_min']) / v_range
    normalized['pred_V_norm'] = (data['pred_V'] - normalized['true_V_min']) / v_range

    ca_range = normalized['true_Ca_max'] - normalized['true_Ca_min'] + 1e-8
    normalized['true_Ca_norm'] = (data['true_Ca'] - normalized['true_Ca_min']) / ca_range
    normalized['pred_Ca_norm'] = (data['pred_Ca'] - normalized['true_Ca_min']) / ca_range

    if fixed:
        for channel, minimum in (('V', -100.0), ('Ca', 0.0)):
            for kind in ('true', 'pred'):
                key = f'{kind}_{channel}'
                normalized[f'{key}_norm'] = (data[key] - minimum) / NRMSE_DENOMINATORS[channel]

    return normalized


def calculate_snapshot_nrmse(data_norm, t_idx):
    """当前帧原始节点的空间 NRMSE，不对时间或插值网格求平均。"""
    return tuple(float(np.sqrt(np.mean((data_norm[f'pred_{channel}_norm'][t_idx] -
                                       data_norm[f'true_{channel}_norm'][t_idx]) ** 2)) * 100)
                 for channel in ('V', 'Ca'))


def plot_error_distribution(data_norm, t_indices, output_dir, error_limits=None, field_limits=None):
    """沿用 AR 参考图：三行类型、三列时刻，原始节点及共享物理色标。"""
    if np.isscalar(t_indices):
        t_indices = [int(t_indices)]
    physical = data_norm.get('fixed_normalization', False)
    x, y = data_norm['x'], data_norm['y']
    limits, scales = {}, {}
    style = {'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 11,
             'xtick.labelsize': 9, 'ytick.labelsize': 9, 'figure.titlesize': 12}
    for channel, filename, label, unit, scale in (
        ('V', 'voltage.png', 'Membrane Potential', 'mV', 1.0),
        ('Ca', 'calcium.png', 'Calcium Concentration', 'nM', 1e6),
    ):
        errors_percent = [np.abs(data_norm[f'pred_{channel}_norm'][index] -
                                data_norm[f'true_{channel}_norm'][index]) * 100 for index in t_indices]
        maximum = max(float(values.max()) for values in errors_percent)
        limits[channel] = float(error_limits[channel]) if error_limits else max(maximum, 1e-6)
        if physical:
            truth, prediction = data_norm[f'true_{channel}'] * scale, data_norm[f'pred_{channel}'] * scale
            bounds = (min(float(truth.min()), float(prediction.min())),
                      max(float(truth.max()), float(prediction.max())))
            low, high = field_limits[channel] if field_limits else bounds
            errors = [np.abs(prediction[index] - truth[index]) for index in t_indices]
            error_max = limits[channel] / 100 * NRMSE_DENOMINATORS[channel] * scale
            color_label = f'{channel} ({unit})'
        else:
            truth, prediction = data_norm[f'true_{channel}_norm'], data_norm[f'pred_{channel}_norm']
            low, high = 0, 1
            errors, error_max = errors_percent, limits[channel]
            color_label = f'Normalized {channel}'
        if high == low:
            high = low + max(abs(low) * .01, 1e-12)
        scales[channel] = [float(low), float(high)]
        with plt.rc_context(style):
            figure, axes = plt.subplots(3, len(t_indices), squeeze=False,
                                        figsize=(4 * len(t_indices), 9), constrained_layout=True)
            for column, index in enumerate(t_indices):
                time_ms = data_norm['times_ms'][index]
                nrmse = calculate_snapshot_nrmse(data_norm, index)[0 if channel == 'V' else 1]
                for row, values in enumerate((truth[index], prediction[index], errors[column])):
                    axis = axes[row, column]
                    artist = axis.scatter(x, y, c=values, s=1, marker='s', linewidths=0,
                                          rasterized=True, cmap=SCI_COLORS['error_cmap'] if row == 2
                                          else SCI_COLORS[f'{channel.lower()}_cmap'],
                                          vmin=0 if row == 2 else low, vmax=error_max if row == 2 else high)
                    extra=data_norm.get('pre_event_display')
                    if extra is not None and time_ms < extra['end_ms']:
                        suffix='v' if channel=='V' else 'ca'
                        extra_true=extra[f'true_{suffix}'][index]
                        extra_pred=extra[f'pred_{suffix}'][index]
                        if physical:
                            extra_values=(extra_true*scale,extra_pred*scale,np.abs(extra_pred-extra_true)*scale)[row]
                        else:
                            minimum=-100. if channel=='V' else 0.
                            denominator=NRMSE_DENOMINATORS[channel]
                            extra_values=((extra_true-minimum)/denominator,(extra_pred-minimum)/denominator,
                                          np.abs(extra_pred-extra_true)/denominator*100)[row]
                        axis.scatter(extra['coords'][:,0],extra['coords'][:,1],c=extra_values,s=1,marker='s',linewidths=0,
                            rasterized=True,cmap=SCI_COLORS['error_cmap'] if row==2 else SCI_COLORS[f'{channel.lower()}_cmap'],
                            vmin=0 if row==2 else low,vmax=error_max if row==2 else high)
                    axis.set_aspect('equal')
                    axis.set(xlim=(x.min() - 2, x.max() + 2), ylim=(y.min() - 2, y.max() + 2),
                             xlabel='x (mm)', ylabel='y (mm)')
                    title = f'{("Truth", "Prediction", "Absolute error")[row]} at {time_ms:g} ms'
                    if row == 2:
                        title += f'\nFrame NRMSE: {nrmse:.3f}%'
                        if extra is not None:
                            title += ' (surviving nodes)'
                    axis.set_title(title)
                    axis.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
                    axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
                    axis.tick_params(top=False, right=False, direction='out')
                    if column == len(t_indices) - 1:
                        colorbar = figure.colorbar(artist, ax=axes[row, :].tolist(), shrink=.8,
                                                   fraction=.025, pad=.015, label=color_label)
                        colorbar.ax.tick_params(labelsize=9)
                        colorbar.set_label(color_label, fontsize=10)
                print(f'  {channel} {time_ms:g} ms: frame NRMSE={nrmse:.6f}%', flush=True)
            figure.suptitle(f"{data_norm['model']} | {label} | shared scales across all shown times")
            path = os.path.join(output_dir, filename)
            figure.savefig(path, dpi=300, bbox_inches='tight', facecolor='white', format='png')
            plt.close(figure)
        print(f'[ OK ] AR-reference-style {channel} comparison saved: {path}', flush=True)
    return limits, scales

def plot_paired_response(coords, times_ms, truth_delta, prediction_delta, output_dir, model_name, response_limits=None):
    """Show intervention-minus-control fields on one shared surviving domain."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    indices = [int(np.flatnonzero(np.isclose(times_ms, value)).item()) for value in (600, 800, 1000)]
    style = {'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
             'xtick.labelsize': 8, 'ytick.labelsize': 8, 'figure.titlesize': 11}
    for channel, name, unit, scale in ((0, 'V', 'mV', 1.), (1, 'Ca', 'nM', 1e6)):
        true = truth_delta[..., channel] * scale
        pred = prediction_delta[..., channel] * scale
        absolute_error = np.abs(pred-true)
        bound = max(float(np.abs(true).max()), float(np.abs(pred).max()), 1e-9)
        error_bound = max(float(absolute_error.max()), 1e-9)
        if response_limits is not None:
            bound, error_bound = response_limits[name]
        denominator = NRMSE_DENOMINATORS[name] * scale
        with plt.rc_context(style):
            figure, axes = plt.subplots(3, 3, figsize=(12,9), constrained_layout=True)
            for column, index in enumerate(indices):
                for row, values in enumerate((true[index], pred[index], absolute_error[index])):
                    axis = axes[row,column]
                    artist = axis.scatter(coords[:,0], coords[:,1], c=values, s=1, marker='s',
                        linewidths=0, rasterized=True, cmap='magma' if row==2 else 'coolwarm',
                        vmin=0 if row==2 else -bound, vmax=error_bound if row==2 else bound)
                    axis.set_aspect('equal')
                    axis.set(xlabel='x (mm)',ylabel='y (mm)')
                    label = ('CRN response', 'AI response', 'Response error')[row]
                    title = f'{label} at {times_ms[index]:g} ms'
                    if row==2:
                        score = np.sqrt(np.mean((pred[index]-true[index])**2))/denominator*100
                        title += f'\nFrame response NRMSE: {score:.3f}%'
                    axis.set_title(title)
                    if column==2:
                        figure.colorbar(artist,ax=axes[row,:].tolist(),shrink=.8,
                            fraction=.025,pad=.015,label=f'Delta {name} ({unit})')
            figure.suptitle(f'{model_name} | response = intervention minus no intervention')
            figure.savefig(output_dir/f'paired_response_{name}.png',dpi=300,bbox_inches='tight')
            plt.close(figure)


def select_three_points(data_norm):
    """选取三个有代表性的点"""
    target_points = [
        (84.4, 30.3),
        (51.4, 52.1),
        (34.4, 74.7)
    ]

    x_coords = data_norm['x']
    y_coords = data_norm['y']

    point_indices = []
    points_info = []

    for i, (target_x, target_y) in enumerate(target_points):
        distances = np.sqrt((x_coords - target_x)**2 + (y_coords - target_y)**2)
        idx = np.argmin(distances)

        x = data_norm['x'][idx]
        y = data_norm['y'][idx]

        point_indices.append(idx)
        points_info.append({
            'index': idx,
            'x': x,
            'y': y,
            'label': ['Point A', 'Point B', 'Point C'][i]
        })

    return point_indices, points_info


def plot_time_series(data_norm, point_indices, points_info, output_dir, history=None, figure_title=None):
    """绘制三个点的时间序列对比图（SCI论文风格）"""
    time_steps = data_norm['times_ms']
    model_label = data_norm['model']
    prediction_label = 'Prediction (>500 ms)' if history is not None else model_label
    start = data_norm.get('forecast_start_index', 1)
    truth_times = np.concatenate((history['times_ms'], time_steps)) if history is not None else time_steps
    forecast_first, forecast_last = float(time_steps[start]), float(time_steps[-1])
    plot_first = float(truth_times[0])

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), facecolor='white')

    pred_colors = [SCI_COLORS['pred'], SCI_COLORS['pred2'], SCI_COLORS['pred3']]

    for col, (idx, info) in enumerate(zip(point_indices, points_info)):
        ax_v = axes[0, col]

        true_v = data_norm['true_V_norm'][:, idx]
        pred_v = data_norm['pred_V_norm'][:, idx]
        plotted_v = np.concatenate(((history['true_V'][:, col] + 100) / 150, true_v)) if history is not None else true_v

        ax_v.plot(truth_times, plotted_v, '-', color=SCI_COLORS['true'],
                 linewidth=1.5, label='Ground Truth', alpha=0.9)
        ax_v.plot(time_steps, pred_v, '--', color=pred_colors[col],
                 linewidth=1.5, label=prediction_label, alpha=0.9)

        nrmse_v = np.sqrt(np.mean((pred_v[start:] - true_v[start:]) ** 2)) * 100

        ax_v.set_title(f"{info['label']} ({info['x']:.1f}, {info['y']:.1f})\nNRMSE: {nrmse_v:.2f}%",
                      fontsize=22, pad=8)
        ax_v.set_xlabel('Time (ms)', fontsize=20)
        ax_v.set_ylabel('Normalized V', fontsize=20)
        ax_v.tick_params(labelsize=18)
        ax_v.grid(alpha=0.3, linestyle='--', linewidth=0.5)
        ax_v.legend(fontsize=8, loc='upper right', framealpha=0.9)
        ax_v.set_ylim(min(-0.05, float(min(plotted_v.min(), pred_v.min())) - .02),
                      max(1.05, float(max(plotted_v.max(), pred_v.max())) + .02))

        ax_ca = axes[1, col]

        true_ca = data_norm['true_Ca_norm'][:, idx]
        pred_ca = data_norm['pred_Ca_norm'][:, idx]
        plotted_ca = np.concatenate((history['true_Ca'][:, col] / .0012, true_ca)) if history is not None else true_ca

        ax_ca.plot(truth_times, plotted_ca, '-', color=SCI_COLORS['true'],
                  linewidth=1.5, label='Ground Truth', alpha=0.9)
        ax_ca.plot(time_steps, pred_ca, '--', color=pred_colors[col],
                 linewidth=1.5, label=prediction_label, alpha=0.9)

        nrmse_ca = np.sqrt(np.mean((pred_ca[start:] - true_ca[start:]) ** 2)) * 100

        ax_ca.set_title(f"NRMSE: {nrmse_ca:.2f}%", fontsize=22, pad=8)
        ax_ca.set_xlabel('Time (ms)', fontsize=20)
        ax_ca.set_ylabel('Normalized Ca', fontsize=20)
        ax_ca.tick_params(labelsize=18)
        ax_ca.grid(alpha=0.3, linestyle='--', linewidth=0.5)
        ax_ca.legend(fontsize=8, loc='upper right', framealpha=0.9)
        ax_ca.set_ylim(min(-0.05, float(min(plotted_ca.min(), pred_ca.min())) - .02),
                       max(1.05, float(max(plotted_ca.max(), pred_ca.max())) + .02))
        if history is not None:
            for axis in (ax_v, ax_ca):
                axis.axvspan(plot_first, 500, color='#d9d9d9', alpha=.3, zorder=0)
                axis.axvline(500, color='#666666', linestyle=':', linewidth=1)
                axis.set_xlim(plot_first, forecast_last)
                axis.set_xticks(np.unique(np.r_[np.linspace(plot_first, forecast_last, 5), 500.]))
                axis.tick_params(axis='x', labelsize=14)
                span = forecast_last - plot_first
                axis.text((500 - plot_first) / (2 * span), .03, 'Observed', transform=axis.transAxes, ha='center', fontsize=10)
                axis.text(((500 + forecast_last) / 2 - plot_first) / span, .03, 'Forecast', transform=axis.transAxes, ha='center', fontsize=10)
        else:
            for axis in (ax_v, ax_ca):
                axis.set_xlim(time_steps[0], time_steps[-1])

    fig.text(0.02, 0.72, 'Membrane\nPotential (V)', fontsize=22,
            fontweight='bold', rotation=90, va='center', ha='center')
    fig.text(0.02, 0.28, 'Calcium\n(Ca)', fontsize=22,
            fontweight='bold', rotation=90, va='center', ha='center')

    title = (f'Input: {plot_first:g}-500 ms | Prediction: {forecast_first:g}-{forecast_last:g} ms | Point NRMSE: prediction only'
             if history is not None else f'Three-point Forecast ({forecast_first:g}-{forecast_last:g} ms)')
    fig.suptitle(figure_title if figure_title is not None else f'{model_label} | {title}',
                 fontsize=18 if history is not None else 24, y=0.98)

    plt.tight_layout(rect=[0.05, 0.02, 1, 0.95])
    out_path = os.path.join(output_dir, "traces.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor='white', format='png')
    plt.close(fig)
    print(f"[ OK ] Time series comparison (SCI style) saved: {out_path}")


def plot_error_histogram(data_norm, t_indices, output_dir):
    """三个时刻的节点绝对误差共用分箱，叠加比较。"""
    if np.isscalar(t_indices):
        t_indices = [int(t_indices)]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    for channel, axis in zip(('V', 'Ca'), axes):
        errors = [np.abs(data_norm[f'pred_{channel}_norm'][index] -
                         data_norm[f'true_{channel}_norm'][index]) * 100 for index in t_indices]
        bins = np.linspace(0, max(max(float(values.max()) for values in errors), 1e-6), 41)
        for index, values in zip(t_indices, errors):
            axis.hist(values, bins=bins, histtype='step', linewidth=2,
                      label=f"{data_norm['times_ms'][index]:g} ms")
        axis.set_title(f'{channel} Node Error Distribution', fontsize=22)
        axis.set(xlabel='Absolute error (%)', ylabel='Number of nodes')
        axis.grid(axis='y', alpha=.3, linestyle='--', linewidth=.5)
        axis.legend(fontsize=14)
    figure.suptitle(f"{data_norm['model']} | Node Errors at Selected Times", fontsize=24)
    path = os.path.join(output_dir, 'error.png')
    figure.savefig(path, dpi=150, bbox_inches='tight', facecolor='white', format='png')
    plt.close(figure)
    print(f'[ OK ] Combined node error distributions saved: {path}', flush=True)


def render(npz, output_dir, model_name, error_limits=None, field_limits=None, core_only=False):
    data = load_npz_data(npz, model_name)
    normalized = left_normalize(data, fixed=True)
    indices = []
    for time_ms in (600, 800, 1000):
        indices.append(int(np.flatnonzero(np.isclose(data['times_ms'], time_ms)).item()))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    limits, scales = plot_error_distribution(normalized, indices, output_dir, error_limits, field_limits)
    points, info = select_three_points(normalized)
    history = None
    with np.load(npz, allow_pickle=False) as archive:
        if 'history_times_ms' in archive:
            history = {'times_ms': archive['history_times_ms'], 'true_V': archive['history_v_points'],
                       'true_Ca': archive['history_ca_points']}
    plot_time_series(normalized, points, info, output_dir, history=history)
    if not core_only:
        plot_error_histogram(normalized, indices, output_dir)
    times = np.concatenate((history['times_ms'], data['times_ms'])) if history is not None else data['times_ms']
    columns, header = [times], ['time_ms']
    for column, (label, point) in enumerate(zip(('A', 'B', 'C'), points)):
        for channel, unit, scale in (('V', 'mV', 1), ('Ca', 'nM', 1e6)):
            for kind in ('true', 'pred'):
                values = data[f'{kind}_{channel}'][:, point] * scale
                if history is not None:
                    prefix = history[f'true_{channel}'][:, column] * scale if kind == 'true' else np.full(len(history['times_ms']), np.nan)
                    values = np.concatenate((prefix, values))
                columns.append(values)
                header.append(f'{label}_{kind}_{channel}_{unit}')
    np.savetxt(output_dir / 'traces.csv', np.stack(columns, axis=1), delimiter=',',
               header=','.join(header), comments='')
    start = normalized['forecast_start_index']
    metadata = {
        'model': model_name,
        'normalization': 'fixed denominators 150 mV / 0.0012 mM',
        'forecast_nrmse_percent_v_ca': list(map(float, calculate_fixed_nrmse(data))),
        'scored_times_ms': [float(data['times_ms'][start]), float(data['times_ms'][-1])],
        'snapshots': [{
            'time_ms': float(data['times_ms'][index]),
            'nrmse_percent_v_ca': list(calculate_snapshot_nrmse(normalized, index)),
            'true_range_mv_nm': [[float(data[f'true_{channel}'][index].min() * scale),
                                  float(data[f'true_{channel}'][index].max() * scale)]
                                 for channel, scale in (('V', 1), ('Ca', 1e6))],
            'pred_range_mv_nm': [[float(data[f'pred_{channel}'][index].min() * scale),
                                  float(data[f'pred_{channel}'][index].max() * scale)]
                                 for channel, scale in (('V', 1), ('Ca', 1e6))],
        } for index in indices],
        'error_limits_percent': limits, 'colormaps': SCI_COLORS,
        'field_limits_mv_nm': scales,
        'error_limits_mv_nm': {channel: limits[channel] / 100 * NRMSE_DENOMINATORS[channel] * scale
                               for channel, scale in (('V', 1), ('Ca', 1e6))},
        'layout': 'rows=truth,prediction,absolute error; columns=time; compact AR-reference style',
        'reference_style': 'viridis fields, magma physical errors, original nodes',
        'spatial_title_metric': 'current frame, original nodes, not interpolated display grid',
        'points': [{**item, 'index': int(item['index'])} for item in info],
    }
    (output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-name', default='Pure ODE')
    parser.add_argument('--core-only', action='store_true', help='voltage, calcium and traces figures only')
    parser.add_argument('--error-max-percent', type=float, nargs=2, metavar=('V_MAX', 'CA_MAX'))
    parser.add_argument('--field-limits-v', type=float, nargs=2, metavar=('MIN', 'MAX'))
    parser.add_argument('--field-limits-ca', type=float, nargs=2, metavar=('MIN', 'MAX'))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run through Slurm on server 254')
    errors = dict(zip(('V', 'Ca'), args.error_max_percent)) if args.error_max_percent else None
    fields = {'V': args.field_limits_v, 'Ca': args.field_limits_ca} if args.field_limits_v else None
    render(args.npz, args.output_dir, args.model_name, errors, fields, args.core_only)


if __name__ == '__main__':
    main()

