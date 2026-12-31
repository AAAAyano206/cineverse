"""Post-review localization from existing upright prints. Never used for acceptance."""
import argparse
import cv2
import numpy as np
from trial012 import BASE,sha,require,write

ROOT=BASE/'research/016/upright'
BOXES={'hood':(155,292,228,317),'door':(408,336,506,369)}
STAGES=['011','013','014','015','016']


def trace():
    prior=original=None
    result=[]
    for key in STAGES:
        path=ROOT/(key+'.png')
        im=cv2.imread(str(path))
        require(im.shape==(552,864,3),'shape')
        if original is None:
            original=prior=im
        entry=dict(stage=key,sha256=sha(path),regions={})
        for name,(x,y,u,v) in BOXES.items():
            m=np.s_[y:v,x:u]
            entry['regions'][name]=dict(mean=float(im[m].mean()),
                mae_from_previous=float(cv2.absdiff(im[m],prior[m]).mean()),
                mae_from_011=float(cv2.absdiff(im[m],original[m]).mean()))
        result.append(entry)
        prior=im
    return dict(posthoc=True,acceptance_metric=False,boxes_xyxy_exclusive=BOXES,stages=result)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('output',type=str)
    from pathlib import Path
    write(Path(cli.parse_args().output),trace())
