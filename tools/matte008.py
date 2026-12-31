"""Isolate and settle the overturned blue car in the original Rainline plate.

The outlines are image-space observations for this shot. On the visible side,
the waist moves with the running gear and the projected contact stays fixed.
"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from impact007 import STRIP
from shell007 import observed

# Upper silhouette follows the rear cap, exposed rear tire, rail, exposed
# front tire and nose. Lower silhouette follows the nose, cabin and rear cap.
# Repeated stations account for the near rear tire rolling into silhouette.
OUTLINES = {
    69: (
        "293 262 301 225 319 186 342 150 354 144 368 142 "
        "370 140 375 128 385 123 397 121 410 123 422 128 433 137 439 142 "
        "450 142 470 146 510 151 548 157 575 160 "
        "584 156 597 153 611 153 624 155 639 161 650 168 658 171 "
        "671 177 684 186 696 196 702 207 706 223",
        "704 244 700 271 693 295 683 316 668 334 648 347 625 357 "
        "595 362 554 354 515 346 478 337 450 329 416 320 377 308 "
        "348 297 321 286 301 277",
    ),
    71: (
        "283 236 294 206 313 174 336 146 346 136 360 133 "
        "373 133 377 123 385 115 395 110 408 112 419 117 431 128 439 137 "
        "451 133 474 138 513 145 548 149 572 151 "
        "581 143 591 139 604 138 618 141 631 148 642 158 650 170 "
        "662 167 675 175 683 183 689 197 693 215",
        "692 242 686 268 673 293 659 314 641 329 623 339 601 344 "
        "576 345 539 340 502 334 469 326 438 318 406 308 368 296 "
        "331 283 306 270 291 252",
    ),
    73: (
        "278 218 294 193 317 169 343 147 354 138 367 134 "
        "377 134 381 123 388 112 400 107 412 108 424 112 433 121 440 135 "
        "452 130 474 134 507 139 541 145 568 149 "
        "576 139 588 133 601 132 613 134 626 141 636 151 644 163 "
        "654 162 663 168 674 178 679 191 681 209",
        "681 226 675 248 666 273 652 292 633 307 612 318 587 322 "
        "560 322 530 319 504 316 475 318 445 315 410 306 371 293 "
        "329 277 301 261 286 238",
    ),
    75: (
        "276 205 295 177 317 161 345 142 357 135 370 133 "
        "380 133 384 122 391 112 403 108 417 109 427 115 436 125 441 135 "
        "452 131 474 137 506 143 532 148 563 153 "
        "571 143 582 138 593 138 605 143 617 151 625 161 631 172 "
        "641 168 650 172 658 182 663 192 664 206",
        "665 226 660 251 647 273 633 286 614 295 593 303 569 307 "
        "548 307 517 310 491 310 465 314 440 308 407 303 366 287 "
        "329 269 300 252 284 224",
    ),
    78: (
        "276 207 287 191 300 176 319 164 345 153 365 147 "
        "389 148 393 136 399 128 410 122 424 122 437 127 447 137 452 150 "
        "464 147 485 152 513 157 539 165 552 169 "
        "560 158 573 152 588 152 601 155 612 162 620 172 623 184 "
        "631 182 643 188 652 192 656 201 657 214",
        "655 231 651 247 638 263 626 276 608 286 586 296 566 302 "
        "545 305 513 305 486 307 460 304 435 303 400 290 366 274 "
        "331 263 301 249 286 228",
    ),
    79: (
        "275 201 282 188 293 175 300 172 303 165 309 161 "
        "324 159 331 159 338 161 341 162 349 159 365 154 381 151 390 152 "
        "393 142 400 132 408 129 421 129 432 132 "
        "440 139 445 154 466 155 490 159 517 165 541 174 552 176 "
        "561 167 572 162 585 164 603 175 615 193 "
        "625 190 637 193 644 200 649 210 652 226",
        "652 239 647 254 636 270 623 282 603 291 582 300 563 306 "
        "543 308 514 309 487 311 459 307 433 306 400 294 366 279 "
        "329 265 300 249 282 228",
    ),
    80: (
        "275 187 282 180 292 175 299 173 302 161 309 156 "
        "323 152 330 152 337 154 343 160 351 159 365 156 383 156 397 158 "
        "402 148 407 140 418 136 430 136 440 141 "
        "446 149 450 163 469 164 493 168 518 174 542 178 552 180 "
        "560 174 573 172 586 176 600 186 614 202 "
        "624 199 635 204 643 210 648 221 649 232",
        "649 246 644 263 634 275 620 286 600 294 579 300 556 303 "
        "537 306 512 305 485 307 458 307 432 301 401 292 367 276 "
        "334 260 300 246 281 220",
    ),
    81: (
        "274 183 281 174 290 168 299 166 301 153 308 146 "
        "324 143 331 144 339 147 343 154 351 154 367 153 382 151 399 155 "
        "403 145 409 138 419 134 429 133 443 137 "
        "450 145 452 158 470 163 494 165 518 173 540 176 552 179 "
        "559 170 572 168 585 176 598 188 608 206 "
        "619 204 631 207 639 213 643 224 645 233",
        "644 248 640 262 628 276 615 285 595 292 575 297 554 298 "
        "536 302 510 302 484 303 458 301 433 298 400 287 364 271 "
        "329 256 300 239 280 218",
    ),
    82: (
        "275 184 281 168 290 163 300 159 303 149 309 142 "
        "323 135 330 136 336 140 342 151 347 151 364 151 381 151 397 153 "
        "403 144 408 136 417 132 428 131 440 135 "
        "449 146 450 158 470 163 493 170 516 176 539 183 549 184 "
        "560 176 573 173 585 180 595 192 601 209 "
        "617 208 626 216 634 221 638 229 641 238",
        "641 251 636 263 627 275 614 283 595 287 575 290 557 293 "
        "535 294 509 293 482 295 456 294 428 288 398 283 362 267 "
        "329 249 301 233 281 216",
    ),
    86: (
        "277 183 280 168 288 157 297 153 298 144 302 137 "
        "318 130 326 130 333 135 340 143 347 142 368 140 386 141 400 143 "
        "403 133 409 125 417 121 431 122 441 126 "
        "448 135 450 149 466 153 485 157 513 166 532 172 540 175 "
        "549 165 559 164 570 169 579 181 584 195 "
        "596 198 605 203 612 210 617 217 621 231",
        "620 244 616 259 608 268 595 277 578 281 557 285 537 285 "
        "519 286 494 285 468 287 442 285 416 280 389 268 355 253 "
        "326 239 300 223 282 204",
    ),
    90: (
        "281 177 284 163 291 157 298 156 300 146 303 137 "
        "314 132 324 132 332 135 338 143 345 142 365 138 381 137 399 140 "
        "402 131 406 124 415 121 425 119 437 122 "
        "444 130 445 146 461 150 482 156 505 164 523 167 529 166 "
        "536 160 547 156 557 156 569 160 576 170 "
        "580 189 588 197 595 201 600 209 601 223",
        "600 236 599 250 593 260 581 268 563 273 547 276 526 277 "
        "505 278 485 276 458 279 432 276 410 271 381 259 354 246 "
        "325 231 304 218 285 200",
    ),
    95: (
        "286 165 288 152 294 147 298 146 299 136 303 126 "
        "313 122 324 122 330 125 336 133 342 133 362 132 382 130 402 132 "
        "407 124 412 117 420 114 431 113 439 117 "
        "444 125 446 140 458 143 477 151 493 157 510 163 517 161 "
        "525 154 537 152 547 152 557 156 565 164 "
        "570 184 579 191 584 197 586 208 585 222",
        "584 236 581 248 573 257 561 264 548 268 530 270 510 271 "
        "491 271 471 273 449 273 426 272 404 271 380 262 355 248 "
        "331 232 310 219 291 196",
    ),
}

ROI = (260, 95, 724, 391)
SOURCE_FRAMES = Path(__file__).resolve().parents[1] / ".local" / "007" / "frames"
SILVER = {
    69: (434, 133, 254), 73: (438, 116, 237), 75: (441, 112, 226),
    78: (436, 104, 225), 81: (461, 98, 225), 84: (497, 88, 219),
    88: (548, 86, 212), 91: (589, 82, 207), 95: (641, 79, 202),
}
_REFERENCES = {}


def _contour(frame_number):
    # The early roll has no separate rear-wheel hump. Match those four keys
    # first, then linearly add the upper side profile for the exposed tire.
    keys = tuple(OUTLINES)
    before = max(k for k in keys if k <= frame_number)
    after = min(k for k in keys if k >= frame_number)

    def outline(key):
        top, bottom = [
            np.fromstring(coordinates, sep=" ", dtype=np.float32).reshape(-1, 2)
            for coordinates in OUTLINES[key]
        ]
        if key <= 78:
            # Before that tire enters the outline, its stations lie on the
            # existing rear shoulder.
            x = np.linspace(top[0, 0], top[5, 0], 14)
            rear = np.column_stack((x, np.interp(x, top[:6, 0], top[:6, 1])))
            top = np.concatenate((rear, top[6:]))
        else:
            front = (top[26:29] + top[27:30]) / 2
            top = np.insert(top, [27, 28, 29], front, axis=0)
        return np.concatenate((top, bottom))

    first = outline(before)
    if before == after:
        return first
    amount = (frame_number - before) / (after - before)
    return first + amount * (outline(after) - first)


def _smoothstep(value):
    value = np.clip(value, 0., 1.)
    return value * value * (3. - 2. * value)


@lru_cache(maxsize=27)
def _geometry(frame_number):
    x0, y0, x1, y1 = ROI
    y, x = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    contour = _contour(frame_number) - (x0, y0)
    shape = np.zeros(x.shape, dtype=np.uint8)
    cv2.fillPoly(shape, [np.rint(contour * 16).astype(np.int32)], 255,
                 lineType=cv2.LINE_AA, shift=4)
    belt_rear, belt_front, roof_front, roof_rear = observed(STRIP, frame_number)
    waist = belt_rear[1] + (x - belt_rear[0]) * (
        (belt_front[1] - belt_rear[1]) / (belt_front[0] - belt_rear[0])
    )
    # Stop the contraction at the black roof edge just above the original
    # spray. Away from the cabin the same tilted planes run below the bumpers.
    roof = roof_rear[1] + (x - roof_rear[0]) * (
        (roof_front[1] - roof_rear[1]) / (roof_front[0] - roof_rear[0])
    )
    contact = roof + 4.
    return (x - x0, y - y0, np.float32(waist + 1. - y0),
            np.float32(contact - y0), shape)


def _matte(source, shape, y, waist):
    # Refine only the dry contour. The mist starts where the source no
    # longer offers a clean edge between the car and the road.
    inner = cv2.erode(shape, None, iterations=3)
    outer = cv2.dilate(shape, None, iterations=3)
    mask = np.full(shape.shape, cv2.GC_BGD, dtype=np.uint8)
    mask[outer > 0] = cv2.GC_PR_BGD
    mask[shape >= 128] = cv2.GC_PR_FGD
    mask[inner >= 237] = cv2.GC_FGD
    cv2.setRNGSeed(869)
    cv2.grabCut(source, mask, None, np.zeros((1, 65)), np.zeros((1, 65)),
                1, cv2.GC_INIT_WITH_MASK)
    hard = (mask & 1).astype(np.uint8)
    outer_distance = cv2.distanceTransform(1 - hard, cv2.DIST_L2, 3)
    inner_distance = cv2.distanceTransform(hard, cv2.DIST_L2, 3)
    edge = np.clip((inner_distance - outer_distance) / 3. + .5, 0., 1.)
    original = shape.astype(np.float32) / 255.
    dry = _smoothstep((waist + 4. - y) / 10.)
    alpha = edge * dry + original * (1. - dry)
    return alpha.astype(np.float32)


def set_references(frames):
    """Use supplied BGR observations from the source shot. Clear with {}, or None."""
    global _REFERENCES
    _REFERENCES = {} if frames is None else dict(frames)


@lru_cache(maxsize=9)
def _local_reference(f):
    path = SOURCE_FRAMES / f"{f:02d}.jpg"
    if not path.is_file():
        return None
    return cv2.imread(str(path))


def _reference(f):
    if _REFERENCES:
        return _REFERENCES.get(f)
    return _local_reference(f)


def _silver_bounds(f):
    return (np.interp(f, tuple(SILVER), values)
            for values in zip(*SILVER.values()))


def _silver_plate(frame, f, exclusion, x, y):
    x0, y0, x1, y1 = ROI
    sx, sy, bottom = _silver_bounds(f)
    if sx >= x1 - 80:
        return None
    grey = cv2.cvtColor(frame[:325, :1150], cv2.COLOR_BGR2GRAY)
    loc = np.zeros(grey.shape, dtype=np.uint8)
    loc[int(sy):int(bottom), int(sx):min(int(sx + 330), loc.shape[1])] = 255
    loc[y0:loc.shape[0], x0:x1][exclusion[:loc.shape[0] - y0] > 0] = 0
    tracks = cv2.goodFeaturesToTrack(grey, 160, .012, 5, mask=loc)
    if tracks is None or len(tracks) < 12:
        return None
    source = frame[y0:y1, x0:x1].astype(np.float32)
    best = np.zeros(x.shape, dtype=np.float32)
    fill = np.zeros(source.shape, dtype=np.float32)

    for ref in range(f + 2, min(f + 9, 96)):
        donor = _reference(ref)
        if donor is None:
            continue
        donor_grey = cv2.cvtColor(donor[:325, :1150], cv2.COLOR_BGR2GRAY)
        tx, ty, _ = _silver_bounds(ref)
        guess = tracks + np.float32([tx - sx, ty - sy])
        there, status, _ = cv2.calcOpticalFlowPyrLK(
            grey, donor_grey, tracks, guess, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
        )
        if there is None:
            continue
        back, returned, _ = cv2.calcOpticalFlowPyrLK(
            donor_grey, grey, there, tracks.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW
        )
        if back is None:
            continue
        reliable = (status[:, 0] & returned[:, 0]).astype(bool)
        reliable &= np.linalg.norm(tracks[:, 0] - back[:, 0], axis=1) < 1.0
        if np.count_nonzero(reliable) < 9:
            continue
        warp, inliers = cv2.estimateAffinePartial2D(
            tracks[reliable], there[reliable], ransacReprojThreshold=1.7
        )
        if warp is None or np.count_nonzero(inliers) < 8:
            continue
        if not .83 < warp[0, 0] < 1.13 or abs(warp[1, 0]) > .07:
            continue
        xx = np.float32(warp[0, 0] * (x + x0) + warp[0, 1] * (y + y0) + warp[0, 2])
        yy = np.float32(warp[1, 0] * (x + x0) + warp[1, 1] * (y + y0) + warp[1, 2])
        if np.median(xx - (x + x0)) < 2.:
            continue
        donor_ma = cv2.dilate(_geometry(ref)[4], None, iterations=5)
        occluded = cv2.remap(donor_ma, xx - x0, yy - y0, cv2.INTER_LINEAR)
        clean = cv2.remap(donor, xx, yy, cv2.INTER_LINEAR).astype(np.float32)
        visible = ((exclusion == 0) & (occluded == 0)).astype(np.float32)
        window = (27, 31)
        weight = cv2.boxFilter(visible, -1, window)
        delta = source - clean
        error = np.mean(np.abs(delta), axis=2) * visible
        error = cv2.boxFilter(error, -1, window) / np.maximum(weight, .02)
        shift = cv2.boxFilter(delta * visible[..., None], -1, window)
        shift /= np.maximum(weight[..., None], .02)
        confidence = _smoothstep((25. - error) / 16.) * _smoothstep(weight / .24)
        confidence *= _smoothstep((x + x0 - sx + 4.) / 15.)
        confidence *= _smoothstep((bottom + 8. - y - y0) / 15.)
        confidence *= (occluded == 0) * (1. - .045 * (ref - f - 2))
        use = confidence > best
        best[use] = confidence[use]
        fill[use] = np.clip(clean + np.clip(shift, -21., 21.), 0., 255.)[use]
    return fill, best


# Registration of the clean rear quarter to its lamp centre. The silver
# car moves forward relative to the camera and exposes this patch later.
LAMP = {79: (455,161), 80: (466.5,161), 81: (476,160.3), 82: (488.6,158.3),
        83: (500.6,154.5), 84: (513.2,152.9), 85: (526.5,151), 86: (539.2,149.8),
        87: (552.6,149), 88: (565.4,147.9), 89: (578.4,147.4), 90: (591.7,146.9),
        91: (604.5,145.8), 92: (617.8,144.9), 93: (630.1,144.5), 94: (644.5,143.9),
        95: (658.2,143.2)}


def _quarter(plate, f, x, y):
    if not 79 <= f <= 88:
        return plate
    next_frame = min(95, f+10)
    visible = _reference(next_frame)
    if visible is None:
        return plate
    cx, cy = LAMP[f]
    dx, dy = LAMP[next_frame]
    u = x + ROI[0] - cx
    v = y + ROI[1] - cy
    # Register the shallow foreshortening change between these two views.
    px = np.float32(dx + u*.99)
    py = np.float32(dy + v*.983)
    patch = cv2.remap(visible, px, py, cv2.INTER_LINEAR)
    patch = cv2.GaussianBlur(patch,(0,0),.67).astype(np.float32)
    weight = _smoothstep((u+24.)/12.)*_smoothstep((110.-u)/15.)
    weight *= _smoothstep((v+10.)/9.)*_smoothstep((72.-v)/16.)
    return plate+(patch-plate)*weight[:,:,None]


def _taillight_protect(source, f, x, y):
    if not 79 <= f <= 85:
        return np.zeros(x.shape, dtype=np.float32)
    x0, y0, _, _ = ROI
    rear, _, _ = _silver_bounds(f)
    red = source[..., 2] - np.maximum(source[..., 0], source[..., 1])
    near = _smoothstep((x + x0 - rear + 7.) / 8.)
    near *= _smoothstep((rear + 38. - x - x0) / 8.)
    rows = (y + y0 >= 142.) & (y + y0 < 175.)
    return np.float32(_smoothstep((red - 12.) / 20.) * near * rows)


def _taillight_falloff(plate, f, x, y):
    if not 79 <= f <= 85:
        return
    x0, y0, _, _ = ROI
    rear, _, _ = _silver_bounds(f)
    lower_edge = np.interp(f, [79, 80, 81, 82, 83, 84, 85],
                           [167, 166, 168, 168, 163, 160, 158])
    below = _smoothstep((y + y0 - lower_edge + 1.) / 3.)
    near = _smoothstep((x + x0 - rear + 7.) / 8.)
    near *= _smoothstep((rear + 38. - x - x0) / 12.)
    excess = np.maximum(0., plate[..., 2] - np.maximum(plate[..., 0], plate[..., 1]) - 11.)
    plate[..., 2] -= np.float32(below * near * excess)


def _background(frame, f, source, x, y, alpha):
    # Erase the original motion blur around the edge as well as the opaque
    # silhouette. Recover only the plate needed beneath the shifted matte.
    car = (alpha > .04).astype(np.uint8)
    rear_x = np.min(_contour(f)[:, 0]) - ROI[0]
    exclusion = cv2.dilate(car, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    expanded_rear = cv2.dilate(car, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    exclusion = np.where(x < rear_x + 34., expanded_rear, exclusion)
    plate = cv2.inpaint(source, exclusion, 4, cv2.INPAINT_TELEA).astype(np.float32)

    rows, cols = np.indices(x.shape)
    valid = exclusion == 0
    left = np.maximum.accumulate(np.where(valid, cols, -1000), axis=1)
    right = np.minimum.accumulate(np.where(valid, cols, 1000)[:, ::-1], axis=1)[:, ::-1]
    left_color = source[rows, np.clip(left - 1, 0, x.shape[1] - 1)].astype(np.float32)
    right_color = source[rows, np.clip(right + 1, 0, x.shape[1] - 1)].astype(np.float32)
    d_left, d_right = x - left, right - x
    blend = d_left / np.maximum(d_left + d_right, 1.)
    across = left_color * (1. - blend[..., None]) + right_color * blend[..., None]
    closeness = _smoothstep((110. - d_left - d_right) / 40.)
    agreement = _smoothstep((48. - np.mean(np.abs(left_color - right_color), axis=2)) / 27.)
    fill = (closeness * agreement)[..., None]
    plate = plate * (1. - fill) + across * fill
    left_repair = _smoothstep((rear_x + 34. - x) / 12.)
    left_repair *= _smoothstep((24. - d_left) / 13.)
    plate = plate * (1. - left_repair[..., None]) + left_color * left_repair[..., None]

    silver = _silver_plate(frame, f, exclusion, x, y)
    if silver is not None:
        candidate, confidence = silver
        plate = plate * (1. - confidence[..., None]) + candidate * confidence[..., None]
    _taillight_falloff(plate, f, x, y)
    return plate.astype(np.float32), car, rear_x


def lower(frame, f, dy):
    """Return the original BGR uint8 frame with the car settled by dy pixels."""
    if f < 69 or dy == 0.:
        return frame.copy()
    if f > 95 or not 0. < dy <= 17.:
        raise ValueError("the settling plate covers frames 69–95 and 0–17 pixels")
    if frame.shape != (768, 1344, 3) or frame.dtype != np.uint8:
        raise ValueError("expected the original 1344×768 BGR uint8 frame")

    dy = np.float32(dy)
    x0, y0, x1, y1 = ROI
    source = frame[y0:y1, x0:x1]
    src = source.astype(np.float32)
    x, y, waist, contact, shape = _geometry(f)
    alpha = _matte(source, shape, y, waist)
    preserve_lamp = _taillight_protect(src, f, x, y)
    alpha *= 1. - preserve_lamp
    # Analytically invert a piecewise linear source-to-destination map.
    # The upper two axles, floor and waist have exactly the same travel.
    # Keep the map increasing even at the shortest projected window.
    pinned = np.maximum(contact, waist + dy + 1.)
    shifted_waist = waist + dy
    amount = np.clip((pinned - y) / (pinned - shifted_waist), 0., 1.)
    sample_y = y - np.float32(dy) * amount
    moved_alpha = cv2.remap(alpha, x, sample_y, cv2.INTER_LINEAR)

    clean, car, rear_x = _background(frame, f, source, x, y, alpha)
    foreground = np.clip(src - clean * (1. - alpha[..., None]),
                         0., 255. * alpha[..., None])
    moved = cv2.remap(foreground, x, sample_y, cv2.INTER_LINEAR)
    distance = cv2.distanceTransform(1 - car, cv2.DIST_L2, 3)
    edge_width = 4. + 3. * _smoothstep((rear_x + 31. - x) / 16.)
    shoulder = _smoothstep((edge_width - distance) / (edge_width - 1.))
    shoulder *= min(1., dy / 4.)
    shoulder *= _smoothstep((waist + 3. - y) / 12.)
    erase = np.maximum(car.astype(np.float32), shoulder)[..., None]
    base = src * (1. - erase) + clean * erase
    if 79 <= f <= 88:
        # A continuous rim must show through the gap between the two
        # silhouettes, including the previously merged dark tire edges.
        cx, cy = LAMP[f]
        ux, vy = x + x0 - cx, y + y0 - cy
        circle = np.hypot(ux - 61., vy - 38.)
        seam = _smoothstep((39. - circle)/12.)
        seam *= _smoothstep((vy - 1.)/11.)*_smoothstep((63. - vy)/6.)
        seam *= min(1.,(89.-f)/3.)*min(1.,(f-78.)/2.)
        zone = _smoothstep((ux+4.)/15.)*_smoothstep((104.-ux)/19.)
        zone *= _smoothstep((vy+1.)/10.)*_smoothstep((46.-vy)/9.)
        zone *= min(1.,(86.-f)/2.) if f < 86 else 0.
        w = np.maximum(np.maximum(seam,zone)[...,None],erase)
        patch = _quarter(base, f, x, y)
        base = base + (patch-base)*w
    result = moved + base * (1. - moved_alpha[..., None])
    result = result * (1. - preserve_lamp[..., None]) + src * preserve_lamp[..., None]
    result = np.where((sample_y != y)[..., None], result, src)
    out = frame.copy()
    out[y0:y1, x0:x1] = np.clip(np.rint(result), 0, 255).astype(np.uint8)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=int)
    parser.add_argument("dy", type=float)
    parser.add_argument("--root", type=Path, default=Path(".local"))
    args = parser.parse_args()
    source_path = args.root / "007" / "frames" / f"{args.frame:02d}.jpg"
    original = cv2.imread(str(source_path))
    if original is None:
        parser.error(f"cannot open source frame {source_path}")
    rendered = lower(original, args.frame, args.dy)
    output = args.root / "008" / "matte" / f"{args.frame:02d}-{args.dy:g}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), rendered):
        parser.error(f"cannot write trial frame {output}")
    print(output)
