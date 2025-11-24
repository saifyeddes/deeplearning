import os, pickle
script_dir = os.path.dirname(os.path.abspath(__file__))
files = [f for f in os.listdir(script_dir) if f.lower().endswith('.pkl')]
if not files:
    print('No .pkl files found')
for f in files:
    path = os.path.join(script_dir, f)
    try:
        size = os.path.getsize(path)
    except Exception as e:
        print(f'{f}: cannot stat file: {e}')
        continue
    print(f'{f}: {size} bytes')
    try:
        with open(path, 'rb') as fh:
            start = fh.read(64)
        print('  first 64 bytes (hex):', start.hex() if start else '<empty>')
    except Exception as e:
        print('  cannot read start bytes:', e)
    try:
        with open(path, 'rb') as fh:
            obj = pickle.load(fh)
        print('  unpickle: OK, type=', type(obj))
    except Exception as e:
        print('  unpickle: ERROR ->', type(e).__name__, str(e))
