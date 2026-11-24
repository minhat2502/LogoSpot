"""Write a YOLO config after moving/extracting this dataset, e.g. on Kaggle."""
from pathlib import Path
import argparse,json,sys
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=a.root.resolve();mapping=json.loads((root/'class_mapping.json').read_text(encoding='utf8'))
    for split in ['train','val','test']:assert (root/'images'/split).is_dir() and (root/'labels'/split).is_dir()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text('path: '+json.dumps(root.as_posix(),ensure_ascii=False)+'\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 52\nnames:\n'+''.join(f'  {m["id"]}: {m["name"]}\n' for m in mapping),encoding='utf8');print(a.output.resolve())
