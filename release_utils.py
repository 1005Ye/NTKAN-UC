from pathlib import Path
import gzip,hashlib,json,shutil,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare_network():
    # Large teachers are distributed in byte-exact chunks to fit the hosting API.
    for index in (ROOT/'models').rglob('*.parts.json'):
        spec=json.loads(index.read_text());dst=index.parent/spec['File']
        if not dst.exists():
            with dst.open('wb') as f:
                for entry in spec['Parts']:
                    part=index.parent/entry['File'];assert sha(part)==entry['SHA256'];f.write(part.read_bytes())
        assert sha(dst)==spec['SHA256']
    meta=json.loads((ROOT/'provenance/dataset_identity.json').read_text())
    for system in ['118','2383']:
        dst=ROOT/f'datasets/{system}/network/ptdf.csv'
        if not dst.exists():
            with gzip.open(str(dst)+'.gz','rb') as src,dst.open('wb') as f:shutil.copyfileobj(src,f)
        assert sha(dst)==meta[system]['PTDFUncompressedSHA256']
def selected(system):
    return next(x for x in json.loads((ROOT/'configs/frozen_models.json').read_text()) if x['System']==str(system))
