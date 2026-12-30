"""Create local, anonymized stills. Supply the fixed historical input files from 004-D."""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from audit import file_hash

HERE = Path(__file__).resolve().parents[1]/"research/004"


def capture(source, work):
    import hashlib
    cv2.setNumThreads(1)
    plan = json.loads((HERE/"panels.json").read_text())
    work.mkdir(exist_ok=False,parents=True)
    for tag, asset in plan.items():
        cells = []
        files = [source/r for r in asset["files"]]
        if [file_hash(f) for f in files] != asset["sha256"]:
            raise ValueError("asset changed")
        cap = cv2.VideoCapture(str(files[0])) if len(files)==1 else None
        try:
            for idx in asset["samples"]:
                if cap:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                    ret, img = cap.read()
                    if not ret or cap.get(cv2.CAP_PROP_POS_FRAMES) != idx+1:
                        raise ValueError("frame seeking")
                else:
                    img = cv2.imread(str(files[idx-1]))
                canvas = np.full((398,572,3), 25, np.uint8)
                f = min(566/img.shape[1],366/img.shape[0])
                im = cv2.resize(img,None,fx=f,fy=f,interpolation=cv2.INTER_AREA)
                h,w = im.shape[:2]
                x,y = (572-w)//2,26+(368-h)//2
                canvas[y:y+h,x:x+w] = im
                cv2.putText(canvas,f"{tag}   {idx:03d}",(10,20),cv2.FONT_HERSHEY_SIMPLEX,.56,
                            (240,225,200),1,cv2.LINE_AA)
                cells.append(canvas)
        finally:
            if cap:
                cap.release()
        for offset in range(0,len(cells),6):
            block = cells[offset:offset+6]
            panel = np.vstack([np.hstack(block[j:j+2]) for j in (0,2,4)])
            name = f"{tag}-{1+offset//6}.jpg"
            if not cv2.imwrite(str(work/name),panel,[cv2.IMWRITE_JPEG_QUALITY,96]):
                raise OSError(name)
            print(name,hashlib.sha256((work/name).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    capture(a.media,a.output)
