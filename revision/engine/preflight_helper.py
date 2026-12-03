import ast
FILES = ["two_stage_training_multidataset.py"]

def definition(path, name, namespace, class_name=None):
    """Lift exactly one inspected definition, not the training module's main code."""
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef)
                     and n.name == class_name).body
    node = next(n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]

def build_source(root, dataset, count, classes, device, torch):
    from MoE_moment.momentfm.models.SS_MOMENT import SageStreamPipeline
    ns = {'SageStreamPipeline': SageStreamPipeline, 'device': device,
          'model_name': 'MOMENT-1-small', 'input_channels': 16, 'num_classes': classes,
          'seq_len': 256, 'reduction': 'concat', 'num_subjects': count, 'sampling_rate': 256.0,
          'dataset_name': dataset}
    tree = ast.parse((root / FILES[0]).read_text(encoding='utf-8-sig'))
    node = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'decoupling_config' for t in n.targets))
    # Use the server's real configuration expression; do not substitute a guessed architecture.
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(root / FILES[0]), 'exec'), ns)
    return definition(root / FILES[0], 'build_model', ns)()
