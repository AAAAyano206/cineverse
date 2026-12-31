"""Reduced-order rollover trajectory in the body frame of research/012.

The body translates along all three axes and rotates about +X only. The road
and one-sided ramp are stationary unilateral constraints. Ground contact uses
normal impulses and Coulomb friction. The roof shares a plastic deformation
coordinate with a force threshold. Pitch, yaw and individual axle loads are
outside this model.
"""

from dataclasses import dataclass
from math import cos, degrees, exp, hypot, pi, sin


FPS = 24
FRAMES = 7 * FPS
G = 9.81
MASS = 1540.0
ROLL_INERTIA = 640.0
CG_Z = -.13
AXLES = (-1.3559783445862967, 1.3559783445862965)
HALF_TRACK = .7458566218500935
TIRE_RADIUS = .3315332934074559
HUB_Z = -.390
ROAD_Z = 0.0
START_SPEED = 16.6

# The +Y wheels can climb this stationary one-sided test ramp. The +Z
# component of its reaction at positive Y tips the car about +X.
RAMP_X0 = 19.92
RAMP_LENGTH = 1.15
RAMP_GRADE = .385
RAMP_Y_MIN = .42
RAMP_Y_MAX = 1.28
RAMP_ENTRY = .28

# Convex envelope witnesses from the 011 scan registered with research/012.
# The measured body-frame roof crown is .77229 m. The outside flank witnesses
# include the door/mirror profile, which is rigid in this reduced-order model.
ROOF_POINTS = (
    ('roof_neg', -.523, -.658, .734),
    ('roof_neg', -.468, -.565, .755),
    ('roof_center', -.353, 0.0, .773),
    ('roof_pos', -.477, .559, .755),
    ('roof_pos', -.523, .658, .734),
)
FLANK_POINTS = (
    ('flank_neg', -.75, -.936, -.19),
    ('flank_neg', -.60, -.912, .22),
    ('flank_neg', .539, -1.006, .370),
    ('flank_pos', -.75, .936, -.19),
    ('flank_pos', -.60, .912, .22),
    ('flank_pos', .539, 1.006, .370),
)
ROOF_YIELD_N = 35000.0
ROOF_CRUSH_LIMIT = .19
ROOF_FRICTION = .34
ROOF_STIFFNESS = 880000.0
ROOF_DAMPING = 1550.0
TOLERANCE = 2.e-5


def roof_crush_weight(y, z):
    """Roof deformation weight in original local coordinates (also accepts arrays)."""
    def ramp(value):
        if isinstance(value, (int, float)):
            return max(0.0, min(1.0, value))
        return value.clip(0.0, 1.0)

    top = ramp((z - .22) / .46)
    edge = ramp((.98 - abs(y)) / .29)
    return top * top * (3.0 - 2.0 * top) * edge * edge * (3.0 - 2.0 * edge)


@dataclass
class _Contact:
    name: str
    y: float
    z: float
    gap: float
    nx: float = 0.0
    ny: float = 0.0
    nz: float = 1.0
    crush_rate_weight: float = 0.0

    @property
    def normal_arm(self):
        return self.y * self.nz - self.z * self.ny


def _ground_points(sine, cosine, crush):
    # The two wheels of a given side have the same Y/Z envelope. Consecutive
    # samples describe a round tread shoulder and the protruding hub face.
    tire_points = ((-.094, -.321), (-.008, -TIRE_RADIUS),
                   (.075, -TIRE_RADIUS), (.102, -.294), (.106, -.205),
                   (.113, 0.0), (.106, .205), (.102, .294),
                   (.075, TIRE_RADIUS), (-.008, TIRE_RADIUS),
                   (-.094, .321), (-.112, 0.0))
    for sign, name in ((-1, 'tire_neg'), (1, 'tire_pos')):
        points = ((sign * (HALF_TRACK + width), HUB_Z + height)
                  for width, height in tire_points)
        y, z = min(points, key=lambda point: point[0] * sine + point[1] * cosine)
        yield name, y, z, 0.0
    for name, _, y, z in FLANK_POINTS + ROOF_POINTS:
        weight = roof_crush_weight(y, z) if name.startswith('roof') else 0.0
        yield name, y, z - crush * weight, weight


def _ramp(x):
    offset = x - RAMP_X0
    if offset < 0.0 or offset > RAMP_LENGTH:
        return None
    if offset < RAMP_ENTRY:
        return RAMP_GRADE * offset * offset / (2.0 * RAMP_ENTRY), RAMP_GRADE * offset / RAMP_ENTRY
    return RAMP_GRADE * (offset - RAMP_ENTRY * .5), RAMP_GRADE


def _contact_geometry(x, y, z, angle, crush, trip):
    sine, cosine = sin(angle), cos(angle)
    for name, py, pz, weight in _ground_points(sine, cosine, crush):
        pz -= CG_Z
        arm_y = cosine * py - sine * pz
        arm_z = sine * py + cosine * pz
        yield _Contact(name, arm_y, arm_z, z + arm_z - ROAD_Z,
                       crush_rate_weight=-cosine * weight)
    if trip and cosine > -.25:
        for axle in AXLES:
            for tread_angle in (-.15, 0.0, .15, .30, .45, .60, .75, .90, 1.05):
                ramp = _ramp(x + axle + TIRE_RADIUS * sin(tread_angle))
                if ramp is None:
                    continue
                height, grade = ramp
                py = HALF_TRACK + .035
                pz = HUB_Z - CG_Z - TIRE_RADIUS * cos(tread_angle)
                arm_y = cosine * py - sine * pz
                if not RAMP_Y_MIN <= y + arm_y <= RAMP_Y_MAX:
                    continue
                arm_z = sine * py + cosine * pz
                nz = 1.0 / hypot(grade, 1.0)
                yield _Contact('trip', arm_y, arm_z, (z + arm_z - height) * nz,
                               -grade * nz, 0.0, nz)


def _normal_speed(contact, velocity):
    vx, vy, vz, omega = velocity
    return (contact.nx * vx + contact.ny * vy + contact.nz * vz
            + contact.normal_arm * omega)


def _contact_velocity(contacts, velocity, dt, flex, crush_rate, sweeps=14):
    """Iterate contact impulses with a unilateral normal and a friction disk."""
    vx, vy, vz, omega = velocity
    impulses = [[0.0, 0.0, 0.0] for _ in contacts]
    # Kelvin–Voigt spring in the shared roof deformation coordinate, integrated
    # implicitly. Virtual work projects every roof normal into that coordinate.
    flex_response = 1.0 / (ROOF_DAMPING + dt * ROOF_STIFFNESS)
    flex_rest_rate = -ROOF_STIFFNESS * flex * flex_response
    flex_impulse_response = flex_response / dt
    flex_rate = flex_rest_rate
    for _ in range(sweeps):
        for index, (contact, target, friction, long_scale) in enumerate(contacts):
            normal, tx, ty = impulses[index]
            arm = contact.normal_arm
            weight = contact.crush_rate_weight
            normal_error = (target - contact.nx * vx - contact.ny * vy -
                            contact.nz * vz - arm * omega -
                            (crush_rate + flex_rate) * weight)
            updated_normal = max(0.0, normal + normal_error /
                                 (1.0 / MASS + arm * arm / ROLL_INERTIA +
                                  weight * weight * flex_impulse_response))
            delta_normal = updated_normal - normal
            vx += contact.nx * delta_normal / MASS
            vy += contact.ny * delta_normal / MASS
            vz += contact.nz * delta_normal / MASS
            omega += arm * delta_normal / ROLL_INERTIA
            flex_rate += weight * delta_normal * flex_impulse_response

            if contact.name != 'trip':
                updated_tx = tx - vx * MASS
                updated_ty = ty - (vy - contact.z * omega) / (
                    1.0 / MASS + contact.z * contact.z / ROLL_INERTIA)
                limit = friction * updated_normal
                magnitude = hypot(updated_tx / long_scale, updated_ty)
                if magnitude > limit:
                    updated_tx *= limit / magnitude
                    updated_ty *= limit / magnitude
                vx += (updated_tx - tx) / MASS
                vy += (updated_ty - ty) / MASS
                omega -= contact.z * (updated_ty - ty) / ROLL_INERTIA
                tx, ty = updated_tx, updated_ty
            impulses[index] = [updated_normal, tx, ty]
    return (vx, vy, vz, omega), impulses, max(0.0, flex + flex_rate * dt)


def _active_contacts(x, y, z, angle, crush, flex, velocity, dt, trip, previous):
    contacts = []
    for contact in _contact_geometry(x, y, z, angle, crush + flex, trip):
        approach = _normal_speed(contact, velocity)
        extension = max(0.0, contact.crush_rate_weight) * flex
        if contact.gap + min(0.0, approach) * dt > .002 + extension:
            continue
        friction, long_scale, rebound = ROOF_FRICTION, 1.0, 0.0
        if contact.name.startswith('tire'):
            friction, long_scale, rebound = .68, .021, .08
        elif contact.name.startswith('flank'):
            friction, rebound = .33, .12
        elif contact.name == 'trip':
            friction, rebound = 0.0, .10
        target = -contact.gap / dt
        if approach < -1.0 and contact.name not in previous and contact.gap + approach * dt <= 0.0:
            target = max(target, -approach * rebound)
        contacts.append((contact, min(target, 1.3), friction, long_scale))
    return contacts


def _solve_contacts(contacts, velocity, dt, crush, flex, enable_crush):
    solved, impulses, next_flex = _contact_velocity(contacts, velocity, dt, flex, 0.0)
    allowable = ROOF_CRUSH_LIMIT - crush
    if not enable_crush or allowable <= 1.e-9:
        return solved, impulses, 0.0, next_flex
    weights = [max(0.0, contact.crush_rate_weight) for contact, *_ in contacts]

    def load(impulse_array):
        return sum(w * impulse[0] for w, impulse in zip(weights, impulse_array)) / dt

    if load(impulses) <= ROOF_YIELD_N:
        return solved, impulses, 0.0, next_flex
    lower, upper = 0.0, allowable / dt
    solved, impulses, next_flex = _contact_velocity(contacts, velocity, dt, flex, upper)
    if load(impulses) > ROOF_YIELD_N:
        return solved, impulses, allowable, next_flex
    for _ in range(16):
        rate = (lower + upper) * .5
        candidate, candidate_impulses, candidate_flex = _contact_velocity(contacts, velocity, dt, flex, rate)
        if load(candidate_impulses) > ROOF_YIELD_N:
            lower = rate
        else:
            upper = rate
            solved, impulses, next_flex = candidate, candidate_impulses, candidate_flex
    return solved, impulses, upper * dt, next_flex


def _frame(t, x, y, z, angle, velocity, crush, flex, spin, contact, phase, loads):
    vx, vy, vz, omega = velocity
    # Pose and velocities refer to the scan origin, which differs from the CG.
    body_vy = vy + CG_Z * cos(angle) * omega
    body_vz = vz + CG_Z * sin(angle) * omega
    return dict(t=t, x=x, y=y + CG_Z * sin(angle), z=z - CG_Z * cos(angle),
                roll=angle, speed=hypot(vx, body_vy), crush=crush, roof_flex=flex, spin=spin,
                contact=sorted(contact), phase=phase, vx=vx, vy=body_vy, vz=body_vz,
                roll_rate=omega, normal_load=loads[0], trip_load=loads[1],
                roof_load=loads[2])


def solve(*, crush=True, trip=True, substeps=40):
    """Return 168 frames, contact events and numerical diagnostics.

    ``crush=False`` allows elastic flex while locking permanent deformation.
    ``trip=False`` removes the ramp constraint for a straight-running control.
    Frame loads are the peak sample forces over the preceding frame interval.
    Impact force peaks from rigid contacts vary with the integration step.
    """
    if type(substeps) is not int or not 10 <= substeps <= 160:
        raise ValueError('substeps must be an integer between 10 and 160')
    dt = 1.0 / (FPS * substeps)
    x, y, angle = 0.0, 0.0, 0.0
    z = TIRE_RADIUS - HUB_Z + CG_Z
    velocity = (START_SPEED, 0.0, 0.0, 0.0)
    spin, spin_rate = 0.0, START_SPEED / TIRE_RADIUS
    crush_depth, flex = 0.0, 0.0
    present = {'tire_neg', 'tire_pos'}
    phase = 'drive'
    events = dict.fromkeys(('trip', 'side_contact', 'roof_impact', 'rebound',
                            'roof_settle', 'roof_crown_impact', 'crush_start',
                            'crush_last', 'slide', 'stop', 'roll_90', 'roll_180'))
    frames = [_frame(0.0, x, y, z, angle, velocity, crush_depth, flex, spin, present,
                     phase, (MASS * G, 0.0, 0.0))]
    peak_load, peak_ramp, peak_roof = 0.0, 0.0, 0.0
    penetration, correction, peak_angle = 0.0, 0.0, 0.0
    ramp_impulse, plastic_work, roof_clearance = 0.0, 0.0, 0.0
    ramp_penetration, peak_flex = 0.0, 0.0
    frame_loads = [0.0, 0.0, 0.0]
    frame_contact = set()
    static_contacts = set()
    for step in range(1, (FRAMES - 1) * substeps + 1):
        t = step / (FPS * substeps)
        if events['stop'] is not None:
            if step % substeps == 0:
                frames.append(_frame(t, x, y, z, angle, velocity, crush_depth, flex, spin,
                                     frame_contact or static_contacts, phase,
                                     tuple(max(weight, load) for weight, load in
                                           zip((MASS * G, 0.0, MASS * G), frame_loads))))
                frame_contact = set()
                frame_loads = [0.0, 0.0, 0.0]
            continue
        vx, vy, vz, omega = velocity
        free = (vx * exp(-.012 * dt), vy, vz - G * dt, omega * exp(-.036 * dt))
        active = _active_contacts(x, y, z, angle, crush_depth, flex, free, dt, trip, present)
        velocity, impulses, delta_crush, flex = _solve_contacts(
            active, free, dt, crush_depth, flex, crush)
        crush_depth += delta_crush
        if delta_crush > 1.e-7:
            if events['crush_start'] is None:
                events['crush_start'] = t
            events['crush_last'] = t
        peak_flex = max(peak_flex, flex)
        plastic_work += delta_crush * ROOF_YIELD_N
        vx, vy, vz, omega = velocity
        x += vx * dt
        y += vy * dt
        z += vz * dt
        angle += omega * dt
        peak_angle = max(peak_angle, angle)

        loads = [0.0, 0.0, 0.0]
        present = set()
        for (contact, *_), (jn, _, _) in zip(active, impulses):
            if jn / dt < 50.0:
                continue
            present.add(contact.name)
            if contact.name == 'trip':
                loads[1] += jn / dt
                ramp_impulse += jn
            else:
                loads[0] += jn / dt
                if contact.name.startswith('roof'):
                    loads[2] += jn / dt
        peak_load = max(peak_load, loads[0])
        peak_ramp = max(peak_ramp, loads[1])
        peak_roof = max(peak_roof, loads[2])
        frame_contact.update(present)
        frame_loads = [max(a, b) for a, b in zip(frame_loads, loads)]

        support = list(_contact_geometry(x, y, z, angle, crush_depth + flex, trip))
        minimum_gap = min(contact.gap for contact in support if contact.name != 'trip')
        penetration = max(penetration, -minimum_gap)
        ramp_depth = max((0.0,) + tuple(-contact.gap / contact.nz for contact in support
                                       if contact.name == 'trip'))
        ramp_penetration = max(ramp_penetration, ramp_depth)
        adjustment = max(-minimum_gap, ramp_depth)
        if adjustment > TOLERANCE:
            z += adjustment
            correction += adjustment
        roof_gap = min(contact.gap for contact in support if contact.name.startswith('roof'))

        tire = any(name.startswith('tire') for name in present)
        side = any(name.startswith('flank') for name in present)
        if tire and angle < .9:
            spin_rate = vx / TIRE_RADIUS
        else:
            spin_rate *= exp(-dt * (1.35 if loads[2] or events['roof_impact'] else .09))
        spin += spin_rate * dt

        if loads[1] and events['trip'] is None:
            events['trip'] = t
        if side and events['side_contact'] is None:
            events['side_contact'] = t
        if angle >= pi / 2.0 and events['roll_90'] is None:
            events['roll_90'] = t
        if angle >= pi and events['roll_180'] is None:
            events['roll_180'] = t
        if loads[2] and events['roof_impact'] is None:
            events['roof_impact'] = t
        if 'roof_center' in present and events['roof_crown_impact'] is None:
            events['roof_crown_impact'] = t
        if events['roof_impact'] is not None:
            roof_clearance = max(roof_clearance, roof_gap)
            impact_age = t - events['roof_impact']
            if roof_gap >= .008 and minimum_gap >= .007 and impact_age >= .012 and events['roof_settle'] is None:
                if events['rebound'] is None:
                    events['rebound'] = t
                phase = 'bounce'
            elif loads[2] and (events['rebound'] is not None or impact_age > .17):
                if events['rebound'] is not None and events['roof_settle'] is None:
                    events['roof_settle'] = t
                if events['slide'] is None and angle > 175 * pi / 180:
                    events['slide'] = t
                phase = 'slide' if events['slide'] is not None else 'roof_roll'
            elif events['rebound'] is None:
                if events['slide'] is None:
                    phase = 'roof_impact'
            if (phase == 'slide' and hypot(vx, vy) < .035 and abs(vz) < .035
                    and abs(omega) < .040 and roof_gap < .003):
                # Suppress sub-centimeter contact chatter after the body has
                # reached the supported rest thresholds.
                events['stop'] = t
                velocity = (0.0, 0.0, 0.0, 0.0)
                phase = 'stopped'
                static_contacts = present
        elif loads[1]:
            phase = 'trip'
        elif events['trip'] is not None:
            phase = 'rolling'

        if step % substeps == 0:
            frames.append(_frame(t, x, y, z, angle, velocity, crush_depth, flex, spin,
                                 frame_contact, phase, frame_loads))
            frame_contact = set()
            frame_loads = [0.0, 0.0, 0.0]

    return dict(
        fps=FPS, duration=FRAMES / FPS, integration_hz=FPS * substeps,
        variant=dict(crush=crush, trip=trip), frames=frames, events=events,
        geometry=dict(axles=AXLES, half_track=HALF_TRACK, radius=TIRE_RADIUS,
                      hub_z=HUB_Z, cg_z=CG_Z, flank_points=FLANK_POINTS,
                      roof_points=ROOF_POINTS, roof_yield_n=ROOF_YIELD_N,
                      roof_stiffness_n_per_m=ROOF_STIFFNESS, roof_damping_ns_per_m=ROOF_DAMPING,
                      body_mass_kg=MASS, roll_inertia_kg_m2=ROLL_INERTIA),
        trigger=dict(kind='one_side_test_ramp', x0=RAMP_X0, x1=RAMP_X0 + RAMP_LENGTH,
                     y0=RAMP_Y_MIN, y1=RAMP_Y_MAX, entry_length=RAMP_ENTRY,
                     height=_ramp(RAMP_X0 + RAMP_LENGTH - 1.e-9)[0], grade=RAMP_GRADE),
        diagnostics=dict(peak_roll_deg=degrees(peak_angle), peak_ground_load_n=peak_load,
                         peak_trip_load_n=peak_ramp, peak_roof_load_n=peak_roof,
                         raw_ground_penetration_m=penetration,
                         ground_position_correction_m=correction,
                         ramp_normal_impulse_ns=ramp_impulse,
                         raw_ramp_penetration_m=ramp_penetration,
                         peak_roof_flex_m=peak_flex,
                         roof_plastic_work_j=plastic_work,
                         peak_roof_clearance_after_impact_m=roof_clearance))
