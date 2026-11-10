'''
Author: Hong ZHANG
Affiliation: Tsinghua University
Copyright (c) 2026 by Tsinghua University, All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");

Purpose: Compare regional allocation policies on the frozen Muztagh Ata mission.
Reuse the production simulator and LP; keep baseline records immutable.
'''
import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

from src.evaluation import evaluate_trajectory
from src.inputs import load_system_config
from src.operation import make_forecast, simulate, solve_rhc
from src.run import write_json


def regional_budget(soc, observation, power, hardware, settings, parameters, *, remaining_h):
    """Allocate only the current feedback budget, with the shared LP constraints."""
    forecast = {key: np.array([observation[key]]) for key in ('demand_w', 'pv_w', 'air_c')}
    return solve_rhc(soc, forecast, hardware, settings, parameters,
                     remaining_h=remaining_h, body_power_budget_w=power)


def compare(baseline_dir, output_dir):
    """Replay four anchors before evaluating the four declared interventions."""
    baseline_dir, output_dir = Path(baseline_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    originals = {c: json.loads((baseline_dir / c / 'run.json').read_text())
                 for c in ('rbc', 'pid', 'tacs', 'rhc')}
    reference = originals['rhc']
    shared = ('actual', 'hardware', 'settings', 'initial_soc', 'controller_parameters',
              'evaluation_tolerances', 'configuration', 'forcing_sha256')
    for original in originals.values():
        if any(original[key] != reference[key] for key in shared):
            raise ValueError('Frozen controller records do not form a paired cohort.')
    config = load_system_config('subject.json', 'scenario_profiles.json', 'components.json', 2)
    garment = next(g for g in config.garments if g.id == reference['configuration'][2])
    if config.settings != reference['settings'] or config.controllers != reference['controller_parameters']:
        raise ValueError('Current controller configuration differs from the frozen protocol.')
    actual = {key: np.asarray(value) for key, value in reference['actual'].items()}
    forecast = make_forecast(config, garment, actual)
    variants = [(c, c, {}) for c in originals]
    variants += [(c + '_regional', c, {'baseline_allocator': regional_budget})
                 for c in ('rbc', 'pid', 'tacs')]
    variants += [('rhc_coupled', 'rhc', {'rhc_solver': partial(solve_rhc, coupled_regions=True)})]
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(Path('src').glob('*.py'))}
    sources['scripts/compare_control_mechanisms.py'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    for variant, controller, options in variants:
        run = simulate(actual, reference['hardware'], reference['settings'],
                       reference['initial_soc'], controller, reference['controller_parameters'],
                       forecast, **options)
        evaluation = evaluate_trajectory(run, actual, reference['initial_soc'],
                                         reference['hardware'], reference['settings'],
                                         **reference['evaluation_tolerances'])
        record = {key: deepcopy(reference[key]) for key in shared}
        record.update(schema='bgems-mechanism-trajectory-v1', variant=variant, run=run,
                      evaluation=evaluation, source_hashes=sources,
                      baseline_sha256={c: hashlib.sha256((baseline_dir / c / 'run.json').read_bytes()).hexdigest()
                                       for c in originals})
        (output_dir / variant).mkdir()
        write_json(output_dir / variant / 'run.json', record)
        if not evaluation['valid']:
            raise ValueError(f'{variant}: {evaluation["issues"]}')
        anchor_difference = None
        if variant in originals:
            previous = originals[variant]['run']
            differences = []
            for key in ('actions', 'states'):
                if len(run[key]) != len(previous[key]):
                    raise ValueError(f'{variant}: anchor length differs')
                for new, old in zip(run[key], previous[key]):
                    for field in old:
                        if field == 'priority_targets':
                            continue
                        differences.append(float(np.max(np.abs(np.asarray(new[field]) - np.asarray(old[field])))))
            anchor_difference = max(differences, default=0.0)
            if anchor_difference > 1e-6 or run['completed'] != previous['completed']:
                raise ValueError(f'{variant}: anchor differs by {anchor_difference}')
        rows.append(dict(variant=variant, valid=evaluation['valid'],
                         completed=evaluation['mission_completed'],
                         anchor_max_difference=anchor_difference, **evaluation['metrics']))
        write_json(output_dir / 'summary.json', rows)
        print(variant, evaluation['mission_completed'], evaluation['metrics']['mean_service_full_mission'], flush=True)
    return rows


def plot_comparison(directory):
    """Render the predeclared PID comparison without re-running any policy."""
    from scripts.plot_results import COLORS, RC, _style, plt

    directory = Path(directory)
    variants = (
        ('pid', 'A: PID', COLORS['pid'], ':'),
        ('pid_regional', 'B: PID with regional power allocation', '#3498DB', '--'),
        ('rhc', 'C: RHC (ours)', COLORS['rhc'], '-'),
        ('rhc_coupled', 'D: RHC without regional power allocation', '#2ECC71', '-.'),
    )
    with plt.rc_context({**RC, 'pdf.fonttype': 42, 'font.size': 11}):
        fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4))
        for variant, label, color, style in variants:
            record = json.loads((directory / variant / 'run.json').read_text())
            actions, states = record['run']['actions'], record['run']['states']
            if actions:
                times = [a['time_h'] for a in actions] + [states[-1]['time_h']]
                scores = [a['score'] for a in actions]
                axes[0].step(times, scores + [scores[-1]], where='post',
                             color=color, linestyle=style, linewidth=1.6, label=label)
            axes[1].plot([s['time_h'] for s in states], [s['soc'] for s in states],
                         color=color, linestyle=style, linewidth=1.6)
        for index, ylabel in enumerate(('Localized thermal-\ncomfort score', 'SOC')):
            _style(axes[index], 'Elapsed time (h)', ylabel,
                   f'{chr(97 + index)}) Muztagh Ata')
            axes[index].title.set_fontsize(13)
            axes[index].xaxis.label.set_fontsize(12)
            axes[index].yaxis.label.set_fontsize(12)
            axes[index].set_xticks(np.arange(0, 13, 2))
            axes[index].set_xlim(-.6, 12.6)
            axes[index].set_ylim(-.02, 1.05)
        axes[1].axhline(.05, color='black', linestyle='--', linewidth=.8)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', frameon=False, ncol=2, fontsize=10)
        fig.tight_layout(rect=(0, .18, 1, 1))
        for suffix in ('png', 'pdf'):
            fig.savefig(directory / f'control_mechanisms.{suffix}', dpi=300, bbox_inches='tight')
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    compare(args.baseline_dir, args.output_dir)
    plot_comparison(args.output_dir)


if __name__ == '__main__':
    main()
