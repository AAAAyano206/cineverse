"""Anonymize the recorded holdout, with the key kept out of the review directory."""
from batch017 import HOME,read,save,sha,write,require
import numpy as np
import secrets
import cv2
from pathlib import Path


def pack(folder):
    target=folder/'blind'
    target.mkdir()
    good=next(folder/k for k in ['candidate','repair'] if read(folder/k/'receipt.json')['status']=='complete')
    tags=[f'{k}-{a}' for k,seq in [('D',(0,90,120)),('E',(0,270,300)),('F',(0,90,120))] for a in seq]
    order=['16','27']
    secrets.SystemRandom().shuffle(order)
    write(folder/'hidden.json',dict(zip(['X','Y'],order)))
    data={}
    for j,tag in enumerate(tags):
        imgs=[cv2.imread(str(good/(k+'-'+tag+'.png'))) for k in order]
        plate=cv2.copyMakeBorder(np.hstack(imgs),52,0,0,0,cv2.BORDER_CONSTANT,value=(38,32,29))
        for i,x in enumerate('XY'):
            cv2.putText(plate,x+'   /   '+tag,(26+i*864,35),cv2.FONT_HERSHEY_SIMPLEX,
                        .72,(245,240,231),2,cv2.LINE_AA)
        file=target/f'{j+1:02}.jpg'
        save(file,plate)
        data[file.name]=dict(view=tag,sha256=sha(file))
    write(target/'manifest.json',data)


if __name__=='__main__':
    pack(HOME/'027')
