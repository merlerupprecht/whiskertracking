"""
Loads the configuration of the pipeline from two python files: a shared parameter file (params.py) and a computer-specific paths file (paths_local.py or paths_cluster.py).
All uppercase names are read, classes becone groups, and everything is merged into one object.
"""
import os
import importlib.util

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Cfg(dict):
    '''
    A dictionary that also allows attribute access (e.g. cfg.wall.bright_th instead of cfg["wall]["bright_th]).
    '''
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"config has no entry '{key}'") from None
    __setattr__ = dict.__setitem__

def _wrap(obj):
    '''
    Converts dictionaries into cfg objects, so attribute access works on every level.
    '''
    if isinstance(obj, dict):
        return Cfg({k: _wrap(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_wrap(v) for v in obj]
    return obj

def _merge(a, b):
    '''
    This function is used to combine the parameter file and the paths file into one configuration.
    '''
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out

def _load(path):
    '''
    This funciton executes a python config file and collets all uppercase names and converts them to lowercase.
    '''
    spec = importlib.util.spec_from_file_location("config_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def convert(obj):
        if isinstance(obj, type):                                  
            return {k.lower(): convert(v) for k, v in vars(obj).items() if k.isupper()}
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj
    return {k.lower(): convert(v) for k, v in vars(module).items() if k.isupper()}

def load_config(paths_file, params_file=os.path.join("config", "params.py")):
    '''
    This function loads the parameter file and the paths file, merges them and returns one cfg object. Relative paths are resolved from the project folder, so the scripts work regardless of where they are started.
    '''
    data = {}
    for f in (params_file, paths_file):
        f = f if os.path.isabs(f) else os.path.join(PROJECT_ROOT, f)
        data = _merge(data, _load(f))
    for key, value in data.get("paths", {}).items():
        if not os.path.isabs(value):
            data["paths"][key] = os.path.join(PROJECT_ROOT, value)
    return _wrap(data)