"""Make a column-randomized silent still review. Keep the assignment private until sealing."""
import json
from pathlib import Path
import secrets

import cv2

from render011 import ANGLES, WORK, spread, file_hash, require


def main():
    review = WORK.parent/'review'
    review.mkdir(exist_ok=True)
    codes = ('M7','J2')
    groups = ['limited','full']
    secrets.SystemRandom().shuffle(groups)
    with (WORK.parent/'key.json').open('x') as f:
        json.dump(dict(zip(codes,groups)),f)
    frames = {}
    for i,d in enumerate(ANGLES):
        path = review/f'R{i+1}.png'
        panels = [cv2.imread(str(WORK/'candidate'/f'{name}-{d}.png')) for name in groups]
        require(all(a is not None for a in panels),'frames')
        require(cv2.imwrite(str(path),spread(*panels,d,None,codes)), 'save PNG')
        frames[path.name] = dict(angle=d,sha256=file_hash(path))
    with (review/'blind.json').open('x') as f:
        json.dump(dict(columns=codes,frames=frames),f,indent=2)
        f.write('\n')


if __name__=='__main__':
    main()
