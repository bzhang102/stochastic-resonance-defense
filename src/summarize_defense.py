'''
Collects results.json files written by run_defense.py into a Table-3 style summary.

Usage:
    python src/summarize_defense.py --results_dirpath perturb_models/psmnet
'''
import argparse, glob, json, os


parser = argparse.ArgumentParser()
parser.add_argument('--results_dirpath',
    type=str, required=True, help='Root directory searched recursively for results.json')
parser.add_argument('--output_path',
    type=str, default=None, help='Optional path to write the summary as text')
args = parser.parse_args()


def label(entry):
    method = entry['defense_method']
    if method == 'stochastic_resonance':
        if entry['sr_d_x'] == entry['sr_d_y']:
            return 'Ours (d={})'.format(entry['sr_d_x'])
        return 'Ours (dx={}, dy={})'.format(entry['sr_d_x'], entry['sr_d_y'])
    if method == 'randomized_smoothing':
        return 'Randomized Smoothing (s={:g})'.format(entry['sigma_smoothing'])
    if method == 'latent_smoothing':
        return 'Latent Smoothing (s={:g})'.format(entry['sigma_smoothing'])
    return method


if __name__ == '__main__':

    paths = sorted(glob.glob(os.path.join(args.results_dirpath, '**', 'results.json'), recursive=True))

    # Group by attack (noise directory)
    groups = {}
    for path in paths:
        with open(path) as f:
            entry = json.load(f)
        attack = os.path.dirname(os.path.normpath(entry['noise0_dirpath'] or 'clean/clean'))
        groups.setdefault(attack, []).append(entry)

    lines = []
    row = '{:<36}  {:>9}  {:>9}  {:>9}'

    for attack, entries in sorted(groups.items()):
        lines.append('')
        lines.append('Attack: {}'.format(attack))
        lines.append(row.format('', 'MAE', 'RMSE', 'D1-err'))

        key = 'attacked' if 'attacked_none' in entries[0]['results'] else 'clean'
        base = entries[0]['results']['{}_none'.format(key)]
        lines.append(row.format(
            'No Defense', *['{:.2f}'.format(base[k]) for k in ['mae', 'rmse', 'd1']]))

        best = None
        for entry in sorted(entries, key=lambda e: (e['defense_method'], e['sr_d_x'], e['sigma_smoothing'])):
            result = entry['results']['{}_defense'.format(key)]
            lines.append(row.format(
                label(entry), *['{:.2f}'.format(result[k]) for k in ['mae', 'rmse', 'd1']]))
            if entry['defense_method'] == 'stochastic_resonance' and \
                    (best is None or result['mae'] < best['mae']):
                best = result

        if best is not None:
            lines.append(row.format(
                'Error Reduced (%) best SR',
                *['{:.2f}'.format(100.0 * (base[k] - best[k]) / max(base[k], 1e-8))
                  for k in ['mae', 'rmse', 'd1']]))

    summary = '\n'.join(lines)
    print(summary)

    if args.output_path is not None:
        with open(args.output_path, 'w') as f:
            f.write(summary + '\n')
