"""Assign the low interior to the procedural tray once in fitted body space."""
import numpy as np


def interior(field):
    x,y,z=field.local.T
    # Leave the captured sill and bumper skin intact. Narrow towards both overhangs.
    end=np.maximum(0.,abs(x)-1.69)
    half_width=.725-.56*end**2
    inside=(abs(y)<half_width)&(abs(x)<2.13)&(z<-.185)
    # Preserve the leading faces where the bumper rolls back at each corner.
    nose=(x>1.78)&(x+.48*y**2>2.14)
    rejected=inside & ~nose & field.keep
    return field.keep & ~rejected,int(rejected.sum())
