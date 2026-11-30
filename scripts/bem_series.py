"""Index saved Mueller results without loading full T matrices or starting jobs."""
import csv
import json
from pathlib import Path
import sys

HEADER = ('ka', 'source', 'interpolation_error_pct', 'mueller_file', 'array', 'size_index')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def errors_by_size(records):
    errors = {}
    for record in records:
        value = 100 * record['maximum_all16_error_over_reference_M11']
        ka = record['ka']
        errors[ka] = max(value, errors.get(ka, 0))
    return errors


def node_rows(root, results):
    errors = {}
    for report in sorted(root.glob('interpolation/window*/validation.json')):
        for ka, value in errors_by_size(read(report).get('checks', [])).items():
            errors[ka] = max(value, errors.get(ka, 0))
    for node in read(root/'plan.json')['nodes']:
        rec = results.get(str(node['index']))
        ka = node['ka']
        if rec is None:
            yield ka, 'pending', None, '', '', ''
            continue
        if rec['ka'] != ka:
            raise ValueError(f"Размер узла {node['index']} расходится с планом")
        path = Path(rec['mueller_csv'])
        local = root/'mueller'/path.name
        path = local if local.is_file() else root/path
        yield ka, rec['kind'] if path.is_file() else 'missing', errors.get(ka), path, '', ''


def grid_rows(root, results):
    import numpy as np
    model_dir = root/f"model_{results['stage']}"
    model = read(model_dir/'model.json')
    supports = {model['training'][i] for i in model['support_indices']}
    errors = errors_by_size(read(model_dir/'validation.json')['records'])
    path = root/'size_grid.npz'
    with np.load(path) as data:
        sizes = data['ka']
        if len(sizes) != results['sizes'] or 'mueller_um2_per_sr' not in data.files:
            raise ValueError('Содержимое size_grid.npz расходится с results.json')
    for i, ka in enumerate(sizes):
        yield ka, 'direct' if ka in supports else 'interpolated', errors.pop(ka, None), path, 'mueller_um2_per_sr', i
    # Independent controls can lie between published grid points.
    for ka, error in errors.items():
        path = model_dir/f'validation_ka{ka:.8f}.npz'
        yield ka, 'direct' if path.is_file() else 'missing', error, path, 'direct', ''


def solve_rows(root):
    family = None
    sizes = set()
    for manifest in sorted(root.glob('*/calculation.json')):
        plan = read(manifest)
        if plan['task'] != 'average':
            continue
        signature = [plan[key] for key in ('shape', 'index', 'wavelength_um', 'particle', 'particle_file', 'obj')]
        if plan['shape'] == 'prism':
            signature.append(plan['aspect'])
        if family is not None and signature != family:
            raise ValueError('В каталоге несколько форм или материалов. Укажите каталог одной серии.')
        family = signature
        ka = plan['ka']
        if ka in sizes:
            raise ValueError(f'Несколько расчётов для ka={ka:g}. Укажите каталог одной серии.')
        sizes.add(ka)
        summary = manifest.parent/'result_summary.json'
        path = manifest.parent/'result/mueller.csv'
        state = read(summary)['state'] if summary.exists() else 'pending'
        if state == 'complete':
            state = 'direct' if path.is_file() else 'missing'
        yield ka, state, None, path if state != 'pending' else '', '', ''
    if not sizes:
        raise ValueError('Укажите каталог серии с results.json или папками аналитических расчётов bem solve')


def write_series(root, stream):
    root = root.resolve()
    manifest = root/'results.json'
    results = read(manifest) if manifest.is_file() else {}
    if not manifest.is_file():
        rows = solve_rows(root)
    elif isinstance(results.get('nodes'), dict):
        rows = node_rows(root, results['nodes'])
    elif results.get('state') == 'complete' and 'stage' in results and (root/'size_grid.npz').is_file():
        rows = grid_rows(root, results)
    elif isinstance(results.get('sizes'), list):
        rows = []
        for record in results['sizes']:
            path = root/Path(record['fine_run']).name/'mueller_analytic_physical.csv'
            rows.append((record['ka'], 'direct' if path.is_file() else 'missing', None, path, '', ''))
    else:
        raise ValueError('Ожидается каталог серии узлов, прямых решений или готовой сетки run_tmatrix_multisize')
    rows = sorted(rows, key=lambda row: row[0])
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(HEADER)
    writer.writerows(rows)


def show_series(args):
    try:
        write_series(args.directory, sys.stdout)
        return 0
    except (OSError, KeyError, ValueError) as error:
        print(f'bem series: {error}', file=sys.stderr)
        return 2


def register_series(commands):
    parser = commands.add_parser('series', help='сводка сохранённых матриц Мюллера по размерам в CSV')
    parser.add_argument('directory', type=Path, help='каталог серии или родительский каталог расчётов bem solve')
    parser.set_defaults(handler=show_series)
