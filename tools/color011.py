"""Five-still follow-up, leaving optics and opacity untouched."""
import json
import time

import cv2
import numpy as np

from render011 import Capture, WORK, PUBLIC, finish, require, digest, spread, file_hash


def main():
    root = WORK.parent/'color'
    root.mkdir(exist_ok=False)
    start = time.monotonic()
    (root/'reserved.json').write_text(json.dumps({'protocol':file_hash(PUBLIC/'color-probe.md')}))
    capture = Capture(root,WORK.parent/'camry.ply')
    poses = json.loads((PUBLIC/'poses.json').read_bytes())['sweep']
    out = []
    for deg in (0,45,90,120,180):
        pose = poses[deg//3]
        full, ids = capture.draw(**pose)
        capture.cloud[:,15:18] = np.maximum(0.,capture.dc)
        basic, dc_ids = capture.raster.draw(**pose)
        require(np.array_equal(full[:,:,3],basic[:,:,3]) and np.array_equal(ids,dc_ids),
                'geometry or opacity changed')
        original, dc = finish(full), finish(basic)
        reference = cv2.imread(str(WORK/'candidate'/f'scan-{deg}.png'))
        require(np.array_equal(original,reference),'not identical to the candidate')
        fg = full[:,:,3] >= .8
        high = [int((np.ptp(x[fg],axis=1)>90).sum()) for x in (original,dc)]
        path = root/f'color-{deg}.png'
        plate = spread(original,dc,deg,None,['SH 3   /   ORIGINAL','SH 0   /   CONSTANT COLOR'])
        require(cv2.imwrite(str(path),plate),'sheet')
        out.append(dict(deg=deg,opaque=int(fg.sum()),chroma_over_90_sh3_sh0=high,
                        alpha_sha256=digest(full[:,:,3]),winner_sha256=digest(ids),
                        sheet=file_hash(path),rgb_matches_candidate=True,identical_alpha_and_winner=True))
    doc = dict(views=out,wall_s=round(time.monotonic()-start,4))
    (root/'color.json').write_text(json.dumps(doc,indent=2)+'\n')
    for d in out:
        print(d['deg'], d['opaque'], d['chroma_over_90_sh3_sh0'])


if __name__=='__main__':
    main()
